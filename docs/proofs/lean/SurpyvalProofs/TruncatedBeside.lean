import SurpyvalProofs.TruncatedTouch

/-!
# Truncated data and a Weibull: a best answer beside the best limit

Any rows, each with a window of its own. The number to beat is the log-likelihood of one of the laws that a Weibull tends to. Next to that law the Weibulls are above
it if a number worked out from the rows is above 0, and then there is a best answer.

* The law that falls like the age to the power `-H`: the mean of the squared log of the age over each window less over what is known, added up (`best_beside_fall`).
* The one that rises like the age to the power `b`: the same with the age to the power `b` (`best_beside_rise`).
* The flat law: `flatGap` (`best_beside_flat`), and if every window has a start and an end the squared logs again (`best_beside_flat_closed`).

This is Theorem 6 (a), its mirror image, (b) and (c) of `docs/proofs/truncated.rst`, for the Weibull. The means are written out, and `fallSquare_is_mean` and
`flatMean_is_mean` show that they are the integrals.
-/

open Real Set Filter Topology Asymptotics

namespace Surpyval.Truncated

variable {rows : List Row}

/-! ## The first step away from a limit -/

/-- For a small `b > 0` the function is `v + d * b ^ k`, but for an error that is small beside `b ^ k`. -/
def FirstStep (k : ℕ) (f : ℝ → ℝ) (v d : ℝ) : Prop := (fun b => f b - (v + d * b ^ k)) =o[𝓝[>] 0] fun b => b ^ k

namespace FirstStep

variable {k : ℕ} {f g : ℝ → ℝ} {v d v' d' : ℝ}

lemma const (v : ℝ) : FirstStep k (fun _ => v) v 0 := by
  unfold FirstStep; simp only [zero_mul, add_zero, sub_self]; exact isLittleO_zero _ _

lemma congr (h : FirstStep k f v d) (e : ∀ b, 0 < b → g b = f b) : FirstStep k g v d :=
  IsLittleO.congr' h (by filter_upwards [self_mem_nhdsWithin] with b hb; rw [e b hb]) EventuallyEq.rfl

lemma of_eq (h : FirstStep k f v d) (hv : v' = v) (hd : d' = d) : FirstStep k f v' d' := by rw [hv, hd]; exact h

lemma add (h : FirstStep k f v d) (h' : FirstStep k g v' d') : FirstStep k (fun b => f b + g b) (v + v') (d + d') :=
  (IsLittleO.add h h').congr_left fun b => by ring

lemma mul (c : ℝ) (h : FirstStep k f v d) : FirstStep k (fun b => c * f b) (c * v) (c * d) :=
  (IsLittleO.const_mul_left h c).congr_left fun b => by ring

lemma sub (h : FirstStep k f v d) (h' : FirstStep k g v' d') : FirstStep k (fun b => f b - g b) (v - v') (d - d') :=
  ((h.add (h'.mul (-1))).congr fun b _ => by ring).of_eq (by ring) (by ring)

lemma sum {F : Row → ℝ → ℝ} {V D : Row → ℝ} (h : ∀ row ∈ rows, FirstStep k (F row) (V row) (D row)) :
    FirstStep k (fun b => (rows.map fun row => F row b).sum) (rows.map V).sum (rows.map D).sum := by
  induction rows with
  | nil => simpa using const (k := k) 0
  | cons r rs ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h r List.mem_cons_self).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))

lemma of_deriv (h : HasDerivWithinAt f d (Ioi 0) 0) (hv : f 0 = v) : FirstStep 1 f v d :=
  (hasDerivWithinAt_iff_isLittleO.mp h).congr (fun b => by simp only [sub_zero, smul_eq_mul, pow_one, hv]; ring) fun b => by simp

lemma tendsto (h : FirstStep k f v d) (hk : k ≠ 0) : Tendsto f (𝓝[>] 0) (𝓝 v) := by
  have t : Tendsto (fun b : ℝ => b ^ k) (𝓝[>] 0) (𝓝 0) := by
    have := ((continuous_pow k).tendsto (0:ℝ)).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    rwa [zero_pow hk] at this
  have h1 := (IsLittleO.trans_tendsto h t).add ((t.const_mul d).const_add v)
  simpa using h1

/-- The log of such a function. -/
lemma log (h : FirstStep k f v d) (hk : k ≠ 0) (hv : 0 < v) : FirstStep k (fun b => Real.log (f b)) (Real.log v) (d / v) := by
  have h1 := (hasDerivAt_iff_isLittleO.mp (hasDerivAt_log hv.ne')).comp_tendsto (h.tendsto hk)
  have big : (fun b => f b - v) =O[𝓝[>] 0] fun b : ℝ => b ^ k := by
    have h2 : (fun b : ℝ => d * b ^ k) =O[𝓝[>] 0] fun b : ℝ => b ^ k := (isBigO_refl _ _).const_mul_left d
    exact ((IsLittleO.isBigO h).add h2).congr_left fun b => by ring
  have h3 := IsLittleO.trans_isBigO h1 big
  exact (h3.add (IsLittleO.const_mul_left h (v⁻¹))).congr_left fun b => by
    simp only [Function.comp, smul_eq_mul]; field_simp; ring

/-- It is above its limit next to it, if the first step is up. -/
lemma above (h : FirstStep k f v d) (hd : 0 < d) : ∀ᶠ b in 𝓝[>] 0, v < f b := by
  filter_upwards [IsLittleO.def h (half_pos hd), self_mem_nhdsWithin] with b hb h0
  have h0 : 0 < b := h0
  have hp : 0 < b ^ k := pow_pos h0 k
  rw [norm_eq_abs, norm_eq_abs, abs_of_pos hp, abs_le] at hb
  nlinarith [mul_pos hd hp]

end FirstStep

/-! ## Means of what is known, and of the window -/

/-- The mean of something over the window of a row less its mean over what is known, times the weight. `g x` is its value at the age `x`, `m p q` its mean from `p`
to `q`. -/
noncomputable def meanGap (g : ℝ → ℝ) (m : ℝ → WithTop ℝ → ℝ) (row : Row) : ℝ :=
  row.n * (m row.l row.r - match row.seen with
    | .failedAt x => g x
    | .running x => m x row.r
    | .failedBy x => m row.l x
    | .failedBetween a b => m a b)

/-- The mean of the squared log of the age from `p` to `q` under the law that falls like the age to the power `-H` (`fallSquare_is_mean`). -/
noncomputable def fallSquare (H p : ℝ) (q : WithTop ℝ) : ℝ :=
  (p ^ (-H) * (log p ^ 2 + 2 * log p / H + 2 / H ^ 2) - onEnd (fun q => q ^ (-H) * (log q ^ 2 + 2 * log q / H + 2 / H ^ 2)) q) / fallMass H p q

/-- It is that mean. -/
theorem fallSquare_is_mean {H p : ℝ} (hH : 0 < H) (hp : 0 < p) :
    (∀ q : ℝ, p < q → fallSquare H p q = (∫ x in p..q, log x ^ 2 * fallDens H x) / fallMass H p q) ∧
      fallSquare H p ⊤ = (∫ x in Ioi p, log x ^ 2 * fallDens H x) / fallMass H p ⊤ := by
  set G : ℝ → ℝ := fun x => x ^ (-H) * (log x ^ 2 + 2 * log x / H + 2 / H ^ 2) with hG
  have hd : ∀ x, 0 < x → HasDerivAt (fun x => -G x) (log x ^ 2 * fallDens H x) x := by
    intro x hx
    have h1 := hasDerivAt_rpow_const (x := x) (p := -H) (Or.inl hx.ne')
    have h2 := hasDerivAt_log hx.ne'
    have h3 := ((h2.pow 2).add ((h2.const_mul 2).div_const H)).add_const (2 / H ^ 2)
    refine (h1.mul h3).neg.congr_deriv ?_
    unfold fallDens
    have e : x ^ (-H) = x ^ (-H - 1) * x := by rw [← rpow_add_one hx.ne', sub_add_cancel]
    simp only [Pi.add_apply, Pi.pow_apply]
    rw [e]; field_simp; ring
  constructor
  · intro q hpq
    have hpos : ∀ x ∈ uIcc p q, 0 < x := fun x hx => by rw [uIcc_of_le hpq.le] at hx; exact hp.trans_le hx.1
    have hc : ContinuousOn (fun x => log x ^ 2 * fallDens H x) (uIcc p q) := by
      unfold fallDens
      exact ((continuousOn_log.mono fun x hx => (hpos x hx).ne').pow 2).mul
        (continuousOn_const.mul (ContinuousOn.rpow_const continuousOn_id fun x hx => Or.inl (hpos x hx).ne'))
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x hx => hd x (hpos x hx)) hc.intervalIntegrable]
    unfold fallSquare
    congr 1
    show G p - G q = _; ring
  · have lim : Tendsto (fun x => -G x) atTop (𝓝 0) := by
      have t : ∀ n : ℕ, Tendsto (fun x : ℝ => log x ^ n * x ^ (-H)) atTop (𝓝 0) := by
        intro n
        have := (isLittleO_log_rpow_rpow_atTop (n : ℝ) hH).tendsto_div_nhds_zero
        refine this.congr' ?_
        filter_upwards [eventually_gt_atTop 0] with x hx
        rw [rpow_natCast, rpow_neg hx.le, div_eq_mul_inv]
      have := ((((t 2).add (((t 1).const_mul (2 / H)))).add ((t 0).const_mul (2 / H ^ 2)))).neg
      simp only [mul_zero, add_zero, neg_zero] at this
      refine this.congr fun x => ?_
      simp only [hG]; ring
    rw [MeasureTheory.integral_Ioi_of_hasDerivAt_of_nonneg (a := p) (g := fun x => -G x) ((hd p hp).continuousAt.continuousWithinAt) (fun x hx => hd x (hp.trans hx))
      (fun x hx => by unfold fallDens; have : 0 < x := hp.trans hx; positivity) lim]
    unfold fallSquare
    congr 1
    show G p - 0 = _; ring

/-- The number `D₊` of the page: of the units that entered late, the mean of the squared log of the age over the window less over what is known, added up. -/
noncomputable def fallGap (rows : List Row) (H : ℝ) : ℝ := by
  classical exact (rows.map fun row => if 0 < row.l then meanGap (fun x => log x ^ 2) (fallSquare H) row else 0).sum

section Six

variable (h : ∀ row ∈ rows, row.Legal)
include h

/-! ## Next to the law that falls -/

omit h in
/-- one stretch of a window -/
lemma ahead_fall {H p : ℝ} (hH : 0 < H) (hp : 0 < p) {q : WithTop ℝ} (hpq : (p : WithTop ℝ) < q) {l : ℝ} (hl : 0 < l) (hlp : l ≤ p) :
    FirstStep 1 (fun b => -((H + b) * cum l p b) + onEnd (fun q => log (1 - exp (-((H + b) * cum p q b)))) q)
      (-(H * cum l p 0) + onEnd (fun q => log (1 - exp (-(H * cum p q 0)))) q) (-(H / 2) * fallSquare H p q + (1 / H + log l + H * log l ^ 2 / 2)) := by
  have hk : HasDerivWithinAt (fun b : ℝ => H + b) 1 (Ioi 0) 0 := ((hasDerivAt_id (0:ℝ)).const_add H).hasDerivWithinAt
  have c0 : ∀ x y : ℝ, cum x y 0 = log y - log x := fun x y => by unfold cum; rw [ite_eq_left rfl]
  have part : ∀ x y : ℝ, 0 < x → x ≤ y → HasDerivWithinAt (fun b => (H + b) * cum x y b) (1 * cum x y 0 + (H + 0) * ((log y ^ 2 - log x ^ 2) / 2)) (Ioi 0) 0 :=
    fun x y hx hxy => hk.mul (cum_slope hx hxy)
  have A := part l p hl hlp
  induction q with
  | top =>
    refine FirstStep.of_eq (FirstStep.of_deriv ((A.neg).add_const 0) (by simp)) rfl ?_
    rw [c0]
    show -(H / 2) * ((p ^ (-H) * (log p ^ 2 + 2 * log p / H + 2 / H ^ 2) - 0) / p ^ (-H)) + _ = _
    have := (rpow_pos_of_pos hp (-H)).ne'
    field_simp; ring
  | coe q =>
    have hpq := WithTop.coe_lt_coe.mp hpq
    have hq := hp.trans hpq
    have B := part p q hp hpq.le
    have hL : 0 < H * cum p q 0 := mul_pos hH (cum_pos_edge hp.le hpq le_rfl (Or.inl hp))
    have hne : 1 - exp (-((H + 0) * cum p q 0)) ≠ 0 := by rw [add_zero]; exact (fail_pos hL).ne'
    have C := (B.neg.exp.const_sub 1).log hne
    refine FirstStep.of_eq (FirstStep.of_deriv (A.neg.add C) (by simp [onEnd])) rfl ?_
    rw [c0, c0, add_zero]
    show -(H / 2) * ((p ^ (-H) * (log p ^ 2 + 2 * log p / H + 2 / H ^ 2) - q ^ (-H) * (log q ^ 2 + 2 * log q / H + 2 / H ^ 2)) / (p ^ (-H) - q ^ (-H))) + _ = _
    rw [c0] at hL
    have e1 : q ^ (-H) = p ^ (-H) * exp (-(H * (log q - log p))) := by
      rw [rpow_def_of_pos hp, rpow_def_of_pos hq, ← exp_add]; ring_nf
    have hP := (rpow_pos_of_pos hp (-H)).ne'
    have hE := (fail_pos hL).ne'
    simp only [Pi.neg_apply, add_zero, c0]
    rw [e1]
    generalize exp (-(H * (log q - log p))) = E at hE ⊢
    generalize p ^ (-H) = Q at hP ⊢
    have e2 : Q - Q * E = Q * (1 - E) := by ring
    rw [e2]
    field_simp; ring

omit h in
/-- one row that entered late -/
lemma ahead_fall_row {row : Row} (h : row.Legal) (hl : 0 < row.l) {H : ℝ} (hH : 0 < H) :
    FirstStep 1 (fun b => row.adds b (H + b)) (underLaw (fallMass H) (fallDens H) row) (H / 2 * meanGap (fun x => log x ^ 2) (fallSquare H) row) := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  rw [under_fall h hl hH]
  have W := ahead_fall hH hl hlr hl le_rfl
  simp only [cum_self, mul_zero, neg_zero, zero_add] at W
  have S := ahead_fall hH (hl.trans_le hls) hstop hl hls
  have c0 : ∀ x y : ℝ, cum x y 0 = log y - log x := fun x y => by unfold cum; rw [ite_eq_left rfl]
  obtain ⟨seen, l, r, n⟩ := row
  unfold Row.adds meanGap
  cases seen with
  | failedAt x =>
    have hx : 0 < x := hl.trans_le hls
    have hk : HasDerivWithinAt (fun b : ℝ => H + b) 1 (Ioi 0) 0 := ((hasDerivAt_id (0:ℝ)).const_add H).hasDerivWithinAt
    have D := ((hk.log (by simpa using hH.ne')).add (((hasDerivAt_id (0:ℝ)).mul_const (log x)).hasDerivWithinAt (s := Ioi 0))).sub (hk.mul (cum_slope hl hls))
    have T := FirstStep.of_deriv (f := fun b => log (H + b) + b * log x - (H + b) * cum l x b) D rfl
    refine FirstStep.of_eq (FirstStep.congr (((T.sub W).add (FirstStep.const (-log x))).mul n) fun b _ => ?_) ?_ ?_
    · simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd]; ring
    · simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd, add_zero]; ring
    · simp only [Row.aliveAt, c0, add_zero]
      field_simp; ring
  | running x =>
    refine FirstStep.of_eq (FirstStep.congr ((S.sub W).mul n) fun b _ => ?_) ?_ ?_
    · simp only [Row.exact, Row.aliveAt, Row.goneBy]; ring_nf
    · simp only [Row.exact, Row.aliveAt, Row.goneBy]; ring
    · simp only [Row.aliveAt, Row.goneBy]; ring
  | failedBy x =>
    refine FirstStep.of_eq (FirstStep.congr ((S.sub W).mul n) fun b _ => ?_) ?_ ?_
    · simp only [Row.exact, Row.aliveAt, Row.goneBy]; ring_nf
    · simp only [Row.exact, Row.aliveAt, Row.goneBy]; ring
    · simp only [Row.aliveAt, Row.goneBy]; ring
  | failedBetween a c =>
    refine FirstStep.of_eq (FirstStep.congr ((S.sub W).mul n) fun b _ => ?_) ?_ ?_
    · simp only [Row.exact, Row.aliveAt, Row.goneBy]; ring_nf
    · simp only [Row.exact, Row.aliveAt, Row.goneBy]; ring
    · simp only [Row.aliveAt, Row.goneBy]; ring

omit h in
/-- the chance to have failed by `q` differs from 1 by less than any power of the shape -/
lemma ahead_start {H q : ℝ} (hH : 0 < H) (hq : 0 < q) : FirstStep 1 (fun b => log (1 - exp (-((H + b) * cum 0 q b)))) 0 0 := by
  unfold FirstStep
  have t1 : Tendsto (fun b : ℝ => b * (16 / H ^ 2)) (𝓝[>] 0) (𝓝 0) := by
    have := ((continuous_mul_const (16 / H ^ 2)).tendsto (0:ℝ)).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    rwa [zero_mul] at this
  have t2 : Tendsto (fun b : ℝ => q ^ b) (𝓝[>] 0) (𝓝 1) := by
    have := ((continuous_const_rpow hq.ne').tendsto (0:ℝ)).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    rwa [rpow_zero] at this
  rw [isLittleO_iff]
  intro c hc
  filter_upwards [t1.eventually_lt_const hc, t2.eventually_const_lt (show (1:ℝ) / 2 < 1 by norm_num), self_mem_nhdsWithin,
    nhdsWithin_le_nhds (Iio_mem_nhds (show 0 < H / 2 by positivity))] with b h1 h2 h0 h3
  have h0 : 0 < b := h0
  have h3 : b < H / 2 := h3
  set u := (H + b) * cum 0 q b with hu
  have e : cum 0 q b = q ^ b / b := by unfold cum; rw [ite_eq_right h0.ne', zero_rpow h0.ne', sub_zero]
  have hu1 : H / (2 * b) ≤ u := by
    rw [hu, e, div_le_iff₀ (by positivity)]
    have : (H + b) * (q ^ b / b) * (2 * b) = (H + b) * (2 * q ^ b) := by field_simp
    rw [this]; nlinarith
  have hu0 : 1 < H / (2 * b) := by rw [lt_div_iff₀ (by positivity)]; linarith
  have hu2 : 0 < u := by linarith
  -- the exponential
  have x1 := quadratic_le_exp_of_nonneg hu2.le
  have x2 : exp (-u) ≤ 2 / u ^ 2 := by
    rw [exp_neg, inv_le_comm₀ (exp_pos u) (by positivity), inv_div]; nlinarith
  have x3 : exp (-u) ≤ 1 / 2 := by
    rw [exp_neg]
    have : (2:ℝ) ≤ exp u := by linarith [add_one_le_exp u, hu1.trans' hu0.le]
    rw [inv_le_comm₀ (exp_pos u) (by norm_num)]; linarith
  have x4 : 2 / u ^ 2 ≤ 8 * b ^ 2 / H ^ 2 := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have : H ≤ u * (2 * b) := (div_le_iff₀ (by positivity)).mp hu1
    nlinarith [mul_self_le_mul_self hH.le this]
  have x5 := one_sub_inv_le_log_of_pos (show 0 < 1 - exp (-u) by linarith)
  have x6 : -(2 * exp (-u)) ≤ 1 - (1 - exp (-u))⁻¹ := by
    have hp : 0 < 1 - exp (-u) := by linarith
    rw [show 1 - (1 - exp (-u))⁻¹ = -(exp (-u) / (1 - exp (-u))) by field_simp; ring, neg_le_neg_iff, div_le_iff₀ hp]
    nlinarith [exp_pos (-u)]
  have x7 : log (1 - exp (-u)) ≤ 0 := log_nonpos (by linarith) (by linarith [exp_pos (-u)])
  simp only [zero_mul, add_zero, sub_zero, pow_one]
  rw [norm_eq_abs, norm_eq_abs, abs_of_nonpos x7, abs_of_pos h0]
  have x8 : -log (1 - exp (-u)) ≤ b * (16 / H ^ 2) * b := by
    have : b * (16 / H ^ 2) * b = 2 * (8 * b ^ 2 / H ^ 2) := by ring
    linarith
  exact x8.trans (mul_le_mul_of_nonneg_right h1.le h0.le)

omit h in
/-- one row that was watched from the start, and was not known to be alive at any age -/
lemma ahead_fall_start {row : Row} (h : row.Legal) (hl : row.l = 0) (ha : row.aliveAt = 0) {H : ℝ} (hH : 0 < H) : FirstStep 1 (fun b => row.adds b (H + b)) 0 0 := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have h0 : row.exact = 0 := exact_zero fun x e => by have := (exact_parts h ⟨x, e⟩).1; linarith
  have part : ∀ q : WithTop ℝ, ((0:ℝ) : WithTop ℝ) < q → FirstStep 1 (fun b => onEnd (fun q => log (1 - exp (-((H + b) * cum 0 q b)))) q) 0 0 := by
    intro q hq
    induction q with
    | top => exact FirstStep.const 0
    | coe q => exact ahead_start hH (WithTop.coe_lt_coe.mp hq)
  have hgone : row.goneBy = row.stop := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => simp [Row.exact] at h0
    | _ => rfl
  rw [ha] at hstop
  rw [hl] at hlr
  refine FirstStep.of_eq (FirstStep.congr (((part row.goneBy (hgone ▸ hstop)).sub (part row.r hlr)).mul row.n) fun b _ => ?_) (by ring) (by ring)
  unfold Row.adds
  rw [h0, hl, ha, cum_self]; ring

/-- **Theorem 6 (a), next to the law that falls**: for a small shape the log-likelihood is above that of the law by `H / 2` times the shape times this sum. -/
theorem ahead_of_fall (hF : FallAllowed rows) {H : ℝ} (hH : 0 < H) :
    FirstStep 1 (fun b => logLik rows (scaleOf (b, log (H + b))) b) (fallLawLik rows H)
      (H / 2 * fallGap rows H) := by
  classical
  have key := FirstStep.sum (rows := rows) (k := 1) (F := fun row b => row.adds b (H + b)) (V := fun row => if 0 < row.l then underLaw (fallMass H) (fallDens H) row else 0)
    (D := fun row => H / 2 * if 0 < row.l then meanGap (fun x => log x ^ 2) (fallSquare H) row else 0) fun row hr => by
      by_cases hl : 0 < row.l
      · rw [ite_eq_left hl, ite_eq_left hl]; exact ahead_fall_row (h row hr) hl hH
      · rw [ite_eq_right hl, ite_eq_right hl, mul_zero]
        have hl' : row.l = 0 := le_antisymm (not_lt.mp hl) (h row hr).2.1
        exact ahead_fall_start (h row hr) hl' (le_antisymm (not_lt.mp fun k => hl (hF row hr k)) (alive_nonneg (h row hr))) hH
  rw [List.sum_map_mul_left] at key
  refine key.congr fun b hb => ?_
  unfold logLik
  refine sum_eq_of fun row hr => ?_
  rw [Row.adds_eq (h row hr) hb, exp_log (by linarith)]

/-- **Theorem 6 (a).** The best limit is the law that falls like the age to the power `-H`, and the squared logs of the ages in the data are less, in the mean, than
under that law seen through the same windows. Then there is a best answer. -/
theorem best_beside_fall (hF : FallAllowed rows) {H : ℝ} (hH : 0 < H) (hB : numberToBeat rows ≤ (fallLawLik rows H : ℝ))
    (hD : 0 < fallGap rows H) : ∃ a b, IsBest rows a b := by
  obtain ⟨b, h1, h2⟩ := (((ahead_of_fall h hF hH).above (mul_pos (half_pos hH) hD)).and self_mem_nhdsWithin).exists
  have h2 : 0 < b := h2
  exact (best_iff_reaches_number h).mpr ⟨_, b, scaleOf_pos (p := (b, log (H + b))) h2, h2, hB.trans (by exact_mod_cast h1.le)⟩

/-! ## Next to the law that rises -/

/-- **Theorem 6 (a), the mirror image.** The best limit is the law that rises like the age to the power `b`. For the units whose window has an end take the mean of
the age to that power under the law, over the window less over what is known; for the others less what they lived through. If the sum is above 0 (`middles` in
`RareFailures.lean`), there is a best answer. -/
theorem best_beside_rise (hR : RiseAllowed rows) {b : ℝ} (hb : 0 < b) (hB : numberToBeat rows ≤ (riseLawLik rows b : ℝ)) (hD : 0 < middles rows b) : ∃ a b, IsBest rows a b := by
  classical
  have ho := (rise_iff h).mp hR
  obtain ⟨d, hd, hsl⟩ := slopes_near h ho hb (eps := middles rows b / 2) (by linarith)
  have hw : sumRows rows Row.freeWeight = 0 := List.sum_eq_zero fun y hy => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
    exact (Row.freeWeight_pos (h row hr)).2 (ho row hr)
  have split : ∀ lam, 0 < lam → rateLik rows b lam = sumRows rows fun row => row.smooth b lam := fun lam hlam => by
    rw [rateLik_split h hb hlam, hw, zero_mul, zero_add]
  have at0 : (sumRows rows fun row => row.smooth b 0) = riseLawLik rows b := by
    unfold riseLawLik sumRows
    refine sum_eq_of fun row hr => ?_
    obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
    have ho' := ho row hr
    have hlegal := h row hr
    obtain ⟨seen, l, r, n⟩ := row
    induction r with
    | top =>
      rw [ite_eq_right (not_not.mpr rfl)]
      cases seen with
      | running x => simp [Row.smooth, Row.exact, Row.goneBy, onEnd]
      | failedAt x => exact absurd ⟨WithTop.coe_lt_top x, rfl⟩ ho'
      | failedBy x => exact absurd ⟨WithTop.coe_lt_top x, rfl⟩ ho'
      | failedBetween a c => exact absurd ⟨WithTop.coe_lt_top c, rfl⟩ ho'
    | coe r =>
      rw [ite_eq_left WithTop.coe_ne_top]
      unfold Row.smooth underLaw
      cases seen with
      | failedAt x =>
        have hx : 0 < x := lt_of_le_of_lt hl0 hlegal.2.2.1
        have e : b * x ^ b / x = b * x ^ (b - 1) := by rw [rpow_sub_one hx.ne']; ring
        simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd, mul_zero, shareFn_zero, log_one, riseDens, riseMass, e]; ring
      | running x => simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd, mul_zero, shareFn_zero, log_one, riseMass]; ring
      | failedBy x => simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd, mul_zero, shareFn_zero, log_one, riseMass]; ring
      | failedBetween a c => simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd, mul_zero, shareFn_zero, log_one, riseMass]; ring
  have mono : StrictMonoOn (fun lam => sumRows rows fun row => row.smooth b lam) (Icc 0 d) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc _ _) ((continuousOn_smooth_rate h hb).mono fun x hx => hx.1) fun x hx => ?_
    rw [interior_Icc] at hx
    have e : (fun lam => sumRows rows fun row => row.smooth b lam) =ᶠ[𝓝 x] rateLik rows b := by
      filter_upwards [Ioi_mem_nhds hx.1] with lam hlam
      exact (split lam hlam).symm
    rw [e.deriv_eq, (hasDeriv_rateLik h hb hx.1).deriv]
    linarith [hsl x hx.1 hx.2.le]
  have hlt := mono ⟨le_rfl, hd.le⟩ ⟨hd.le, le_rfl⟩ hd
  simp only [at0, ← split d hd] at hlt
  exact (best_iff_reaches_number h).mpr ⟨_, b, scaleAt_pos hd, hb, hB.trans (by exact_mod_cast hlt.le)⟩

end Six

/-! ## Next to the flat law -/

/-- The chance to fail between two logs of the age that shrink to 0 together, over the shrinking factor. -/
lemma ahead_quotient {F f : ℝ → ℝ} {f0 c : ℝ} {k : ℕ} (hF : ∀ u, HasDerivAt F (f u) u)
    (hf : (fun u => f u - (f0 + c * u ^ k)) =o[𝓝 0] fun u : ℝ => u ^ k) (p q : ℝ) :
    FirstStep k (fun b => (F (b * q) - F (b * p)) / b) (f0 * (q - p)) (c * (q ^ (k + 1) - p ^ (k + 1)) / (k + 1)) := by
  unfold FirstStep
  rw [isLittleO_iff]
  intro eps heps
  set M := |p| + |q| + 1 with hM
  have hM0 : 0 < M := by positivity
  set e := eps / (M ^ k * |q - p| + 1) with he
  have he0 : 0 < e := by positivity
  obtain ⟨d, hd, hball⟩ := Metric.eventually_nhds_iff.mp (IsLittleO.def hf he0)
  filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (Iio_mem_nhds (show 0 < d / M by positivity))] with b h0 h1
  have h0 : 0 < b := h0
  have h1 : b * M < d := (lt_div_iff₀ hM0).mp h1
  -- what is left over, and its slope
  have hpsi : ∀ u ∈ Icc (-(b * M)) (b * M), HasDerivWithinAt (fun u => F u - (f0 * u + c * u ^ (k + 1) / (k + 1))) (f u - (f0 + c * u ^ k)) (Icc (-(b * M)) (b * M)) u := by
    intro u _
    have k1 : HasDerivAt (fun u : ℝ => c * u ^ (k + 1) / (k + 1)) (c * u ^ k) u := by
      refine (((hasDerivAt_pow (k + 1) u).const_mul c).div_const ((k:ℝ) + 1)).congr_deriv ?_
      have : (k:ℝ) + 1 ≠ 0 := by positivity
      push_cast; field_simp
    exact ((hF u).sub ((((hasDerivAt_id u).const_mul f0).add k1).congr_deriv (by ring))).hasDerivWithinAt
  have hbound : ∀ u ∈ Icc (-(b * M)) (b * M), ‖f u - (f0 + c * u ^ k)‖ ≤ e * (b * M) ^ k := by
    intro u hu
    have hu' : |u| ≤ b * M := abs_le.mpr hu
    refine (hball (by rw [dist_zero_right, norm_eq_abs]; linarith)).trans ?_
    rw [norm_pow, norm_eq_abs]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg u) hu' k) he0.le
  have inside : ∀ x : ℝ, |x| ≤ M → b * x ∈ Icc (-(b * M)) (b * M) := fun x hx => by
    refine abs_le.mp ?_
    rw [abs_mul, abs_of_pos h0]; exact mul_le_mul_of_nonneg_left hx h0.le
  have hp := inside p (by rw [hM]; linarith [abs_nonneg q])
  have hq := inside q (by rw [hM]; linarith [abs_nonneg p])
  have key := (convex_Icc _ _).norm_image_sub_le_of_norm_hasDerivWithin_le hpsi hbound hp hq
  rw [norm_eq_abs, norm_eq_abs, ← mul_sub, abs_mul, abs_of_pos h0] at key
  rw [norm_eq_abs, norm_eq_abs, abs_of_pos (pow_pos h0 k)]
  have e1 : (F (b * q) - F (b * p)) / b - (f0 * (q - p) + c * (q ^ (k + 1) - p ^ (k + 1)) / (k + 1) * b ^ k) =
      (F (b * q) - (f0 * (b * q) + c * (b * q) ^ (k + 1) / (k + 1)) - (F (b * p) - (f0 * (b * p) + c * (b * p) ^ (k + 1) / (k + 1)))) / b := by
    have : (k:ℝ) + 1 ≠ 0 := by positivity
    field_simp; ring
  rw [e1, abs_div, abs_of_pos h0, div_le_iff₀ h0]
  refine key.trans ?_
  have e2 : e * (M ^ k * |q - p|) ≤ eps := by
    rw [he, div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    nlinarith
  calc e * (b * M) ^ k * (b * |q - p|) = e * (M ^ k * |q - p|) * (b ^ k * b) := by rw [mul_pow]; ring
    _ ≤ eps * (b ^ k * b) := mul_le_mul_of_nonneg_right e2 (by positivity)
    _ = eps * b ^ k * b := by ring

lemma ahead_at {f : ℝ → ℝ} {f0 c : ℝ} {k : ℕ} (hf : (fun u => f u - (f0 + c * u ^ k)) =o[𝓝 0] fun u : ℝ => u ^ k) (y : ℝ) :
    FirstStep k (fun b => f (b * y)) f0 (c * y ^ k) := by
  have t : Tendsto (fun b : ℝ => b * y) (𝓝[>] 0) (𝓝 0) := by
    have := ((continuous_mul_const y).tendsto (0:ℝ)).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    rwa [zero_mul] at this
  have h1 := hf.comp_tendsto t
  have h2 : ((fun u : ℝ => u ^ k) ∘ fun b : ℝ => b * y) =O[𝓝[>] 0] fun b : ℝ => b ^ k :=
    ((isBigO_refl (fun b : ℝ => b ^ k) _).const_mul_left (y ^ k)).congr_left fun b => by simp only [Function.comp]; rw [mul_pow]; ring
  exact (IsLittleO.trans_isBigO h1 h2).congr_left fun b => by simp only [Function.comp]; rw [mul_pow]; ring

/-- Minus the chance to survive the hazard `lam * exp u`, and its slope. -/
noncomputable def lostAt (lam u : ℝ) : ℝ := -exp (-(lam * exp u))

noncomputable def lossRate (lam u : ℝ) : ℝ := lam * exp u * exp (-(lam * exp u))

lemma hasDeriv_lostAt (lam u : ℝ) : HasDerivAt (lostAt lam) (lossRate lam u) u :=
  (((hasDerivAt_exp u).const_mul lam).neg.exp.neg).congr_deriv (by simp only [lossRate, Pi.neg_apply]; ring)

lemma lossRate_first (lam : ℝ) : (fun u => lossRate lam u - (lam * exp (-lam) + lam * exp (-lam) * (1 - lam) * u ^ 1)) =o[𝓝 0] fun u : ℝ => u ^ 1 := by
  have h1 : HasDerivAt (lossRate lam) (lam * exp (-lam) * (1 - lam)) 0 := by
    have h2 := (hasDerivAt_exp 0).const_mul lam
    refine (h2.mul h2.neg.exp).congr_deriv ?_
    simp only [Pi.neg_apply, exp_zero, mul_one]; ring
  refine (hasDerivAt_iff_isLittleO.mp h1).congr (fun u => ?_) fun u => by simp
  simp only [lossRate, exp_zero, mul_one, sub_zero, smul_eq_mul, pow_one]; ring

lemma lossRate_second : (fun u => lossRate 1 u - (exp (-1) + -(exp (-1) / 2) * u ^ 2)) =o[𝓝 0] fun u : ℝ => u ^ 2 := by
  -- `u - exp u` to the second order
  have h1 : (fun u : ℝ => u - exp u + 1 + u ^ 2 / 2) =o[𝓝 0] fun u : ℝ => u ^ 2 := by
    have : (fun u : ℝ => u - exp u + 1 + u ^ 2 / 2) =O[𝓝 0] fun u : ℝ => u ^ 3 := by
      refine IsBigO.of_bound 1 ?_
      filter_upwards [Metric.ball_mem_nhds (0:ℝ) one_pos] with u hu
      rw [Metric.mem_ball, dist_zero_right, norm_eq_abs] at hu
      have k1 := Real.exp_bound hu.le (n := 3) (by norm_num)
      simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at k1
      rw [norm_eq_abs, norm_eq_abs, abs_pow, one_mul, abs_sub_comm] at *
      refine le_trans (le_of_eq ?_) (k1.trans ?_)
      · congr 1; push_cast; ring
      · push_cast; nlinarith [pow_nonneg (abs_nonneg u) 3]
    refine this.trans_isLittleO ?_
    have := (isLittleO_pow_pow (𝕜 := ℝ) (show 2 < 3 by norm_num))
    exact this
  have t : Tendsto (fun u : ℝ => u - exp u + 1) (𝓝 0) (𝓝 0) := by
    have : Continuous fun u : ℝ => u - exp u + 1 := by fun_prop
    simpa using this.tendsto 0
  have h2 := (hasDerivAt_iff_isLittleO.mp (hasDerivAt_exp 0)).comp_tendsto t
  have big : (fun u : ℝ => u - exp u + 1) =O[𝓝 0] fun u : ℝ => u ^ 2 := by
    have := (isBigO_refl (fun u : ℝ => u ^ 2) (𝓝 0)).const_mul_left (1 / 2 : ℝ)
    exact (h1.isBigO.sub this).congr_left fun u => by ring
  have h3 : (fun u : ℝ => exp (u - exp u + 1) - 1 - (u - exp u + 1)) =o[𝓝 0] fun u : ℝ => u ^ 2 := by
    refine IsLittleO.trans_isBigO (h2.congr (fun u => ?_) fun u => ?_) big
    · simp only [Function.comp, exp_zero, sub_zero, smul_eq_mul, mul_one]
    · simp only [Function.comp, sub_zero]
  refine ((h3.add h1).const_mul_left (exp (-1))).congr_left fun u => ?_
  have e : lossRate 1 u = exp (-1) * exp (u - exp u + 1) := by
    unfold lossRate; rw [← exp_add, one_mul, ← exp_add]; ring_nf
  rw [e]; ring

/-- The mean of the log of the age to the power `k` from `p` to `q` under the flat law (`flatMean_is_mean`). -/
noncomputable def flatMean (k : ℕ) (p : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (q : ℝ) => (log q ^ (k + 1) - log p ^ (k + 1)) / ((k + 1) * (log q - log p))

/-- It is that mean. -/
theorem flatMean_is_mean {p q : ℝ} (k : ℕ) (hp : 0 < p) (hpq : p < q) : flatMean k p q = (∫ x in p..q, log x ^ k * flatDens x) / flatMass p q := by
  have hpos : ∀ x ∈ uIcc p q, 0 < x := fun x hx => by rw [uIcc_of_le hpq.le] at hx; exact hp.trans_le hx.1
  have hk : (k:ℝ) + 1 ≠ 0 := by positivity
  have hd : ∀ x ∈ uIcc p q, HasDerivAt (fun x => log x ^ (k + 1) / (k + 1)) (log x ^ k * flatDens x) x := fun x hx => by
    refine (((hasDerivAt_log (hpos x hx).ne').pow (k + 1)).div_const ((k:ℝ) + 1)).congr_deriv ?_
    have := (hpos x hx).ne'
    unfold flatDens; push_cast; field_simp
  have hc : ContinuousOn (fun x => log x ^ k * flatDens x) (uIcc p q) := by
    unfold flatDens
    exact ((continuousOn_log.mono fun x hx => (hpos x hx).ne').pow k).mul (continuousOn_const.div continuousOn_id fun x hx => (hpos x hx).ne')
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd hc.intervalIntegrable]
  have : log q - log p ≠ 0 := (sub_pos.mpr (log_lt_log hp hpq)).ne'
  show (log q ^ (k + 1) - log p ^ (k + 1)) / ((k + 1) * (log q - log p)) = _ / (log q - log p)
  field_simp

/-- A unit in a window with a start and an end, for a rate `lam` that is held and a small shape, given the slope of the density. -/
lemma ahead_flat_row {row : Row} (h : row.Legal) (hl : 0 < row.l) (hr : row.r ≠ ⊤) {lam c : ℝ} {k : ℕ} (hk : k ≠ 0) (hlam : 0 < lam)
    (hf : (fun u => lossRate lam u - (lam * exp (-lam) + lam * exp (-lam) * c * u ^ k)) =o[𝓝 0] fun u : ℝ => u ^ k) :
    FirstStep k (fun b => row.adds b (b * lam)) (underLaw flatMass flatDens row) (-c * meanGap (fun x => log x ^ k) (flatMean k) row) := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have f0 : 0 < lam * exp (-lam) := mul_pos hlam (exp_pos _)
  have xb : ∀ x b : ℝ, 0 < x → x ^ b = exp (b * log x) := fun x b hx => by rw [rpow_def_of_pos hx, mul_comm]
  have cm : ∀ b x y : ℝ, 0 < b → b * lam * cum x y b = lam * (y ^ b - x ^ b) := fun b x y hb => by unfold cum; rw [ite_eq_right hb.ne']; field_simp
  -- a stretch
  have stretch : ∀ p q : ℝ, 0 < p → p < q → FirstStep k (fun b => log ((lostAt lam (b * log q) - lostAt lam (b * log p)) / b)) (log (lam * exp (-lam)) + log (log q - log p))
      (c * flatMean k p q) ∧ ∀ b, 0 < b → -(b * lam * cum row.l p b) + log (1 - exp (-(b * lam * cum p q b))) =
        lam * row.l ^ b + log b + log ((lostAt lam (b * log q) - lostAt lam (b * log p)) / b) := by
    intro p q hp hpq
    have hL : 0 < log q - log p := sub_pos.mpr (log_lt_log hp hpq)
    constructor
    · refine ((ahead_quotient (hasDeriv_lostAt lam) hf (log p) (log q)).log hk (mul_pos f0 hL)).of_eq (log_mul f0.ne' hL.ne').symm ?_
      have : (k:ℝ) + 1 ≠ 0 := by positivity
      have f0' := f0.ne'
      show c * ((log q ^ (k + 1) - log p ^ (k + 1)) / ((k + 1) * (log q - log p))) = _
      have hL' := hL.ne'
      generalize lam * exp (-lam) = z at f0' ⊢
      field_simp
    · intro b hb
      have hg := mul_pos hlam (power_gap hp.le hpq hb)
      rw [cm b _ _ hb, cm b _ _ hb]
      have e : lostAt lam (b * log q) - lostAt lam (b * log p) = exp (-(lam * p ^ b)) * (1 - exp (-(lam * (q ^ b - p ^ b)))) := by
        unfold lostAt; rw [← xb q b (hp.trans hpq), ← xb p b hp, mul_sub, mul_one, ← exp_add]; ring_nf
      rw [e, log_div (mul_pos (exp_pos _) (fail_pos hg)).ne' hb.ne', log_mul (exp_pos _).ne' (fail_pos hg).ne', log_exp]; ring
  obtain ⟨seen, l, r, n⟩ := row
  lift r to ℝ using hr
  have hl : 0 < l := hl
  have hlr : l < r := WithTop.coe_lt_coe.mp hlr
  obtain ⟨W1, W2⟩ := stretch l r hl hlr
  simp only [cum_self, mul_zero, neg_zero, zero_add] at W2
  -- a row that is a range
  have range : ∀ p q : ℝ, 0 < p → p < q → FirstStep k (fun b => n * (-(b * lam * cum l p b) + log (1 - exp (-(b * lam * cum p q b))) - log (1 - exp (-(b * lam * cum l r b)))))
      (n * (log (log q - log p) - log (log r - log l))) (-c * (n * (flatMean k l r - flatMean k p q))) := by
    intro p q hp hpq
    obtain ⟨S1, S2⟩ := stretch p q hp hpq
    refine (((S1.sub W1).mul n).congr fun b hb => ?_).of_eq (by ring) (by ring)
    rw [S2 b hb, W2 b hb]; ring
  obtain ⟨-, -, h⟩ := h
  unfold Row.adds underLaw meanGap
  cases seen with
  | failedAt x =>
    have hx : 0 < x := hl.trans h.1
    have T := (ahead_at hf (log x)).log hk f0
    refine (((T.sub W1).add (FirstStep.const (-log x))).mul n).congr (fun b hb => ?_) |>.of_eq ?_ ?_
    · have := W2 b hb
      have e : log (lossRate lam (b * log x)) = log lam + b * log x - lam * x ^ b := by
        unfold lossRate; rw [log_mul (by positivity) (exp_pos _).ne', log_mul hlam.ne' (exp_pos _).ne', log_exp, log_exp, ← xb x b hx]; ring
      simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd]
      rw [this, e, cm b _ _ hb, log_mul hb.ne' hlam.ne']; ring
    · show n * (log (1 / x) - log (log r - log l)) = _
      rw [one_div, log_inv]; ring
    · have f0' := f0.ne'
      show -c * (n * (flatMean k l r - log x ^ k)) = _
      generalize lam * exp (-lam) = z at f0' ⊢
      field_simp; ring
  | running x =>
    refine ((range x r (hl.trans_le h.1) (WithTop.coe_lt_coe.mp h.2)).congr fun b hb => ?_).of_eq rfl rfl
    simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd]; ring
  | failedBy x =>
    refine ((range l x hl h.1).congr fun b hb => ?_).of_eq rfl rfl
    simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd]; ring
  | failedBetween a e =>
    refine ((range a e (hl.trans_le h.1) h.2.1).congr fun b hb => ?_).of_eq rfl rfl
    simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd]; ring

/-- The number `D₀` of the page, for the share `1 - exp (-lam)` before the flat law: the units that were alive at one age and had failed by another, with the mean of
the log of the age over what is known less over the window; those only known to have failed by an age; and those only known to have been alive at one. A window
without a start or an end counts 0 there (`log 0 = 0` in Lean). -/
noncomputable def flatGap (rows : List Row) (lam : ℝ) : ℝ := by
  classical exact (rows.map fun row => if 0 < row.aliveAt then
      if row.stop ≠ ⊤ then -((1 - lam) * meanGap (fun x => log x ^ 1) (flatMean 1) row) else -(lam * (row.n * (log row.aliveAt - log row.l)))
    else if row.stop ≠ ⊤ then lam * exp (-lam) / (1 - exp (-lam)) * (row.n * (onEnd log row.stop - onEnd log row.r)) else 0).sum

section Flat

variable (h : ∀ row ∈ rows, row.Legal)
include h

omit h in
open Classical in
lemma flat_one_row {row : Row} (h : row.Legal) (hF : 0 < row.aliveAt → row.stop ≠ ⊤ → 0 < row.l ∧ row.r ≠ ⊤) {lam : ℝ} (hlam : 0 < lam) :
    FirstStep 1 (fun b => row.adds b (b * lam))
      ((if 0 < row.l ∧ row.r ≠ ⊤ then underLaw flatMass flatDens row else 0) + ((if row.l = 0 ∧ row.r = ⊤ ∧ row.EndsInside then row.n else 0) * log (1 - exp (-lam)) +
        (if row.l = 0 ∧ row.r = ⊤ ∧ row.StartsInside then row.n else 0) * -lam))
      (if 0 < row.aliveAt then if row.stop ≠ ⊤ then -((1 - lam) * meanGap (fun x => log x ^ 1) (flatMean 1) row) else -(lam * (row.n * (log row.aliveAt - log row.l)))
        else if row.stop ≠ ⊤ then lam * exp (-lam) / (1 - exp (-lam)) * (row.n * (onEnd log row.stop - onEnd log row.r)) else 0) := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have hends := ends_iff_lt h
  have hstarts := starts_iff_lt h
  have ha := alive_nonneg h
  have cm : ∀ b x y : ℝ, 0 < b → b * lam * cum x y b = lam * (y ^ b - x ^ b) := fun b x y hb => by unfold cum; rw [ite_eq_right hb.ne']; field_simp
  have dpow : ∀ x : ℝ, 0 < x → HasDerivAt (fun b : ℝ => lam * x ^ b) (lam * log x) 0 := fun x hx =>
    (((hasDerivAt_id (0:ℝ)).const_rpow hx).const_mul lam).congr_deriv (by simp)
  by_cases h1 : 0 < row.aliveAt
  · rw [ite_eq_left h1]
    by_cases h2 : row.stop ≠ ⊤
    · obtain ⟨h3, h4⟩ := hF h1 h2
      rw [ite_eq_left h2, ite_eq_left ⟨h3, h4⟩, ite_eq_right fun k => h4 k.2.1, ite_eq_right fun k => h4 k.2.1]
      exact (ahead_flat_row h h3 h4 one_ne_zero hlam (lossRate_first lam)).of_eq (by ring) (by ring)
    · rw [ite_eq_right h2]
      push Not at h2
      have hr : row.r = ⊤ := top_le_iff.mp (h2 ▸ hends.2)
      have h0 : row.exact = 0 := exact_zero fun x e => (exact_parts h ⟨x, e⟩).2 h2
      have hgone : row.goneBy = ⊤ := by
        obtain ⟨seen, l, r, n⟩ := row
        cases seen with
        | failedAt x => simp [Row.exact] at h0
        | _ => exact h2
      have e : ∀ b, 0 < b → row.adds b (b * lam) = row.n * -(lam * row.aliveAt ^ b - lam * row.l ^ b) := fun b hb => by
        unfold Row.adds; rw [h0, hgone, hr, cm b _ _ hb]; simp only [onEnd]; ring
      have hE : ¬row.EndsInside := fun k => by have := hends.1.mp k; rw [h2] at this; exact not_top_lt this
      rw [ite_eq_right fun k => k.2 hr, ite_eq_right fun k => hE k.2.2]
      rcases hl0.eq_or_lt with hl | hl
      · have hs : row.StartsInside := hstarts.mpr (hl ▸ h1)
        rw [ite_eq_left ⟨hl.symm, hr, hs⟩]
        refine (((FirstStep.of_deriv (f := fun b : ℝ => lam * row.aliveAt ^ b) (dpow _ h1).hasDerivWithinAt rfl).mul (-row.n)).congr fun b hb => ?_).of_eq ?_ ?_
        · rw [e b hb, ← hl, zero_rpow hb.ne']; ring
        · simp
        · rw [← hl, log_zero]; ring
      · rw [ite_eq_right fun k => hl.ne' k.1]
        refine (((FirstStep.of_deriv (f := fun b : ℝ => lam * row.aliveAt ^ b - lam * row.l ^ b) ((dpow _ h1).sub (dpow _ hl)).hasDerivWithinAt
          rfl).mul (-row.n)).congr fun b hb => ?_).of_eq ?_ ?_
        · rw [e b hb]; ring
        · simp
        · ring
  · have ha0 : row.aliveAt = 0 := le_antisymm (not_lt.mp h1) ha
    have hl : row.l = 0 := le_antisymm (hls.trans ha0.le) hl0
    have hS : ¬row.StartsInside := fun k => by have := hstarts.mp k; linarith
    have h0 : row.exact = 0 := exact_zero fun x e => by have := (exact_parts h ⟨x, e⟩).1; linarith
    have hgone : row.goneBy = row.stop := by
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | failedAt x => simp [Row.exact] at h0
      | _ => rfl
    rw [ite_eq_right h1, ite_eq_right fun k => k.1.ne' hl, ite_eq_right (show ¬(row.l = 0 ∧ row.r = ⊤ ∧ row.StartsInside) from fun k => hS k.2.2)]
    have e : ∀ b, 0 < b → row.adds b (b * lam) = row.n * (onEnd (fun q => log (1 - exp (-(lam * q ^ b)))) row.stop -
        onEnd (fun q => log (1 - exp (-(lam * q ^ b)))) row.r) := fun b hb => by
      unfold Row.adds; rw [h0, hgone, hl, ha0, cum_self]
      simp only [cm b _ _ hb, zero_rpow hb.ne', sub_zero]; ring
    have one : ∀ q : WithTop ℝ, ((0:ℝ) : WithTop ℝ) < q → FirstStep 1 (fun b => onEnd (fun q => log (1 - exp (-(lam * q ^ b)))) q) (onEnd (fun _ => log (1 - exp (-lam))) q)
        (lam * exp (-lam) / (1 - exp (-lam)) * onEnd log q) := by
      intro q hq
      induction q with
      | top => simp only [onEnd, mul_zero]; exact FirstStep.const 0
      | coe q =>
        have hq := WithTop.coe_lt_coe.mp hq
        have hne : 1 - exp (-(lam * q ^ (0:ℝ))) ≠ 0 := by rw [rpow_zero, mul_one]; exact (fail_pos hlam).ne'
        refine (FirstStep.of_deriv (((dpow q hq).neg.exp.const_sub 1).log hne).hasDerivWithinAt (by simp [onEnd])).of_eq rfl ?_
        simp only [onEnd, Pi.neg_apply, rpow_zero, mul_one]; ring
    have hq0 : ((0:ℝ) : WithTop ℝ) < row.stop := by rw [← hgone, ← ha0]; exact hstop
    have hr0 : ((0:ℝ) : WithTop ℝ) < row.r := hl ▸ hlr
    refine ((((one _ hq0).sub (one _ hr0)).mul row.n).congr fun b hb => e b hb).of_eq ?_ ?_
    · by_cases h2 : row.EndsInside
      · by_cases hr : row.r = ⊤
        · rw [ite_eq_left ⟨hl, hr, h2⟩, hr]
          obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.mp (hends.1.mp h2).ne_top
          rw [← hq]; simp only [onEnd]; ring
        · rw [ite_eq_right fun k => hr k.2.1]
          obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.mp (hends.1.mp h2).ne_top
          obtain ⟨r, hr⟩ := WithTop.ne_top_iff_exists.mp hr
          rw [← hq, ← hr]; simp only [onEnd]; ring
      · rw [ite_eq_right fun k => h2 k.2.2]
        have : row.stop = row.r := le_antisymm hends.2 (not_lt.mp fun k => h2 (hends.1.mpr k))
        rw [this]; ring
    · by_cases h2 : row.stop = ⊤
      · have hr : row.r = ⊤ := top_le_iff.mp (h2 ▸ hends.2)
        rw [ite_eq_right (not_not.mpr h2), h2, hr]; ring
      · rw [ite_eq_left h2]; ring

/-- **Theorem 6 (b), next to the flat law**: with the rate held and a small shape, the log-likelihood is above that of the flat law, with the share `1 - exp (-lam)`
of the units without a window before it, by the shape times `flatGap`. -/
theorem ahead_of_flat (hF : FlatAllowed rows) {lam : ℝ} (hlam : 0 < lam) :
    FirstStep 1 (fun b => logLik rows (scaleOf (b, log (b * lam))) b)
      (flatLawLik rows - twoShares (freeFailed rows) (freeRunning rows) + (freeFailed rows * log (1 - exp (-lam)) + freeRunning rows * -lam)) (flatGap rows lam) := by
  classical
  refine ((FirstStep.sum (rows := rows) (k := 1) (F := fun row b => row.adds b (b * lam)) fun row hr => flat_one_row (h row hr) (hF row hr) hlam).congr fun b hb => ?_).of_eq ?_ rfl
  · unfold logLik
    refine sum_eq_of fun row hr => ?_
    rw [Row.adds_eq (h row hr) hb, exp_log (by positivity)]
  · unfold flatLawLik freeFailed freeRunning
    rw [List.sum_map_add, List.sum_map_add, List.sum_map_mul_right, List.sum_map_mul_right]; ring

/-- **Theorem 6 (b).** The best limit is the flat law, `1 - exp (-lam)` is the share of failed units among those without a window (any `lam > 0` if there are none),
and `flatGap` is above 0 there. Then there is a best answer. -/
theorem best_beside_flat (hF : FlatAllowed rows) (hB : numberToBeat rows ≤ (flatLawLik rows : ℝ)) {lam : ℝ} (hlam : 0 < lam)
    (hs : freeFailed rows = (1 - exp (-lam)) * (freeFailed rows + freeRunning rows)) (hD : 0 < flatGap rows lam) : ∃ a b, IsBest rows a b := by
  have e : freeFailed rows * log (1 - exp (-lam)) + freeRunning rows * -lam = twoShares (freeFailed rows) (freeRunning rows) := by
    rcases (add_nonneg (freeFailed_nonneg h) (freeRunning_nonneg h)).eq_or_lt with h0 | h0
    · have h1 := freeFailed_nonneg h
      have h2 := freeRunning_nonneg h
      have e1 : freeFailed rows = 0 := by linarith
      have e2 : freeRunning rows = 0 := by linarith
      rw [e1, e2]; unfold twoShares; ring
    · have e1 : freeFailed rows / (freeFailed rows + freeRunning rows) = 1 - exp (-lam) := by rw [div_eq_iff h0.ne']; exact hs
      have e2 : freeRunning rows / (freeFailed rows + freeRunning rows) = exp (-lam) := by rw [div_eq_iff h0.ne']; linarith
      unfold twoShares; rw [e1, e2, log_exp]
  have key := ahead_of_flat h hF hlam
  rw [e, sub_add_cancel] at key
  obtain ⟨b, h1, h2⟩ := ((key.above hD).and self_mem_nhdsWithin).exists
  have h2 : 0 < b := h2
  exact (best_iff_reaches_number h).mpr ⟨_, b, scaleOf_pos (p := (b, log (b * lam))) h2, h2, hB.trans (by exact_mod_cast h1.le)⟩

/-- **Theorem 6 (c).** Every window has a start and an end, the best limit is the flat law, and the squared logs of the ages in the data are less, in the mean, than
under the flat law seen through the same windows. Then there is a best answer. -/
theorem best_beside_flat_closed (hw : ∀ row ∈ rows, 0 < row.l ∧ row.r ≠ ⊤) (hB : numberToBeat rows ≤ (flatLawLik rows : ℝ))
    (hD : 0 < (rows.map (meanGap (fun x => log x ^ 2) (flatMean 2))).sum) : ∃ a b, IsBest rows a b := by
  classical
  have key := FirstStep.sum (rows := rows) (k := 2) (F := fun row b => row.adds b (b * 1)) fun row hr =>
    ahead_flat_row (h row hr) (hw row hr).1 (hw row hr).2 (c := -(1 / 2)) two_ne_zero one_pos (lossRate_second.congr_left fun u => by ring)
  have e0 : ∀ P : Row → Prop, [DecidablePred P] → (∀ row ∈ rows, ¬P row) → (rows.map fun row => if P row then row.n else 0).sum = 0 := fun P _ hP =>
    List.sum_eq_zero fun y hy => by
      obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
      exact ite_eq_right (hP row hr)
  have e1 : (rows.map (underLaw flatMass flatDens)).sum = flatLawLik rows := by
    unfold flatLawLik freeFailed freeRunning
    rw [e0 _ fun row hr k => (hw row hr).2 k.2.1, e0 _ fun row hr k => (hw row hr).2 k.2.1, (twoShares_zero 0).1, add_zero]
    exact sum_eq_of fun row hr => (ite_eq_left (hw row hr)).symm
  rw [List.sum_map_mul_left] at key
  obtain ⟨b, h1, h2⟩ := ((key.above (by linarith)).and self_mem_nhdsWithin).exists
  have h2 : 0 < b := h2
  refine (best_iff_reaches_number h).mpr ⟨_, b, scaleOf_pos (p := (b, log (b * 1))) h2, h2, hB.trans ?_⟩
  have e2 : logLik rows (scaleOf (b, log (b * 1))) b = (rows.map fun row => row.adds b (b * 1)).sum := by
    unfold logLik
    refine sum_eq_of fun row hr => ?_
    rw [Row.adds_eq (h row hr) h2, exp_log (by linarith)]
  rw [e2, ← e1]
  exact_mod_cast h1.le

end Flat

end Surpyval.Truncated

#print axioms Surpyval.Truncated.fallSquare_is_mean
#print axioms Surpyval.Truncated.flatMean_is_mean
#print axioms Surpyval.Truncated.ahead_of_fall
#print axioms Surpyval.Truncated.ahead_of_flat
#print axioms Surpyval.Truncated.best_beside_fall
#print axioms Surpyval.Truncated.best_beside_rise
#print axioms Surpyval.Truncated.best_beside_flat
#print axioms Surpyval.Truncated.best_beside_flat_closed
