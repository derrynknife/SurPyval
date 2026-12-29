import SurpyvalProofs.TruncatedLimitsReached

/-!
# Members beside a limit law: Theorem 6 (a)

`docs/proofs/truncated.rst`, Theorem 6 (a). Beside the best exponential law `exp (-H y)` there are members of the family whose chances
are those of the law less `e` times a number, and `e` as small as one likes (`Beside`). So the log-likelihood there is `X_+ (H) + e D_+`,
but for less than `e`, and with `D_+ > 0` some member is above the limit.

The page expands the density and bounds what is left over on windows without an end. Here only the chances to live past the ends of the
rows are expanded, each at one age, so nothing has to be uniform.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedBestNear

open TruncatedDefinitions TruncatedLimits TruncatedLimitsRight TruncatedLimitsWhole TruncatedLimitsReached TruncatedLimitsCeiling TruncatedFour

/-! ## Steps of first order -/

section
variable {α : Type*} {u : Filter α} {x e : α → ℝ} {x0 x1 : ℝ}

/-- What moves by `e x1` moves a smooth function by `e x1` times its slope. -/
lemma fun_step {f : ℝ → ℝ} {f' : ℝ} (hf : HasDerivAt f f' x0) (he : ∀ᶠ k in u, 0 < e k) (he0 : Tendsto e u (𝓝 0))
    (hx : Tendsto (fun k => (x k - x0) / e k) u (𝓝 x1)) : Tendsto (fun k => (f (x k) - f x0) / e k) u (𝓝 (f' * x1)) := by
  have h1 : Tendsto x u (𝓝 x0) := by
    have := (hx.mul he0).add_const x0
    rw [mul_zero, zero_add] at this
    exact this.congr' (he.mono fun k hk => by field_simp; ring)
  have h2 : ContinuousAt (dslope f x0) x0 := continuousAt_dslope_same.mpr hf.differentiableAt
  have h3 := (h2.tendsto.comp h1).mul hx
  rw [dslope_same, hf.deriv] at h3
  refine h3.congr fun k => ?_
  have := sub_smul_dslope f x0 (x k)
  rw [smul_eq_mul] at this
  rw [Function.comp_apply, ← this]; ring

lemma log_step (h0 : 0 < x0) (he : ∀ᶠ k in u, 0 < e k) (he0 : Tendsto e u (𝓝 0)) (hx : Tendsto (fun k => (x k - x0) / e k) u (𝓝 x1)) :
    Tendsto (fun k => (log (x k) - log x0) / e k) u (𝓝 (x1 / x0)) := by
  have := fun_step (Real.hasDerivAt_log h0.ne') he he0 hx
  rwa [inv_mul_eq_div] at this

lemma exp_step (he : ∀ᶠ k in u, 0 < e k) (he0 : Tendsto e u (𝓝 0)) (hx : Tendsto (fun k => (x k - x0) / e k) u (𝓝 x1)) :
    Tendsto (fun k => (exp (x k) - exp x0) / e k) u (𝓝 (exp x0 * x1)) := fun_step (Real.hasDerivAt_exp x0) he he0 hx
end

/-- One order more, by L'Hôpital's rule. -/
lemma power_step {G g : ℝ → ℝ} {k : ℝ} {m : ℕ} (hG : ∀ s, HasDerivAt G (g s) s) (h0 : G 0 = 0) (hg : Tendsto (fun s => g s / s ^ m) (𝓝[≠] 0) (𝓝 k)) :
    Tendsto (fun s => G s / s ^ (m + 1)) (𝓝[≠] 0) (𝓝 (k / (m + 1))) := by
  have hm : (m : ℝ) + 1 ≠ 0 := by positivity
  refine HasDerivAt.lhopital_zero_nhdsNE (f' := g) (g' := fun s => (m + 1) * s ^ m) (.of_forall hG)
    (.of_forall fun s => (hasDerivAt_pow (m + 1) s).congr_deriv (by push_cast; simp)) ?_ ?_ ?_ ?_
  · filter_upwards [self_mem_nhdsWithin] with s hs using mul_ne_zero hm (pow_ne_zero _ hs)
  · have := (hG 0).continuousAt.tendsto; rw [h0] at this; exact this.mono_left nhdsWithin_le_nhds
  · have : Tendsto (fun s : ℝ => s ^ (m + 1)) (𝓝 0) (𝓝 (0 ^ (m + 1))) := (continuous_pow _).tendsto 0
    rw [zero_pow (by omega)] at this; exact this.mono_left nhdsWithin_le_nhds
  · exact (hg.div_const (m + 1 : ℝ)).congr fun s => by rw [div_div, mul_comm]

/-- `(e^s - 1 - s) / s²` tends to a half. -/
lemma exp_second : Tendsto (fun s : ℝ => (exp s - 1 - s) / s ^ 2) (𝓝[≠] 0) (𝓝 (1 / 2)) := by
  have h1 : Tendsto (fun s : ℝ => (exp s - 1) / s ^ 1) (𝓝[≠] 0) (𝓝 1) := by
    have := power_step (G := fun s => exp s - 1) (g := exp) (m := 0) (k := 1) (fun s => (Real.hasDerivAt_exp s).sub_const 1) (by simp)
      (by simpa using (continuous_exp.tendsto 0).mono_left nhdsWithin_le_nhds)
    simpa using this
  have := power_step (G := fun s => exp s - 1 - s) (g := fun s => exp s - 1) (m := 1) (fun s => ((Real.hasDerivAt_exp s).sub_const 1).sub (hasDerivAt_id s)) (by simp) h1
  norm_num at this ⊢; exact this

/-! ## What lies beyond an age, and means under the limit law -/

/-- The integral of `g y exp (-H y)` from an age on. -/
noncomputable def beyond (H : ℝ) (g : ℝ → ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 0
  | (y : ℝ) => ∫ v in Ioi y, g v * exp (-(H * v))

@[simp] lemma beyond_top (H : ℝ) (g : ℝ → ℝ) : beyond H g ⊤ = 0 := rfl
@[simp] lemma beyond_coe (H : ℝ) (g : ℝ → ℝ) (y : ℝ) : beyond H g (y : EReal) = ∫ v in Ioi y, g v * exp (-(H * v)) := rfl

/-- The ages from `p` to `q`. -/
def cut (p q : EReal) : Set ℝ := {y | p < (y : EReal) ∧ (y : EReal) ≤ q}

/-- The mean of `g` under the law `exp (-H y)` cut to the stretch from `p` to `q`: the `ḡ` of the page. -/
noncomputable def meanOver (H : ℝ) (g : ℝ → ℝ) (p q : EReal) : ℝ := (∫ y in cut p q, g y * exp (-(H * y))) / ∫ y in cut p q, exp (-(H * y))

/-- The mean over what is known of a unit: `g` itself at a known time of failure. -/
noncomputable def meanSeen (H : ℝ) (g : ℝ → ℝ) : LineSeen → ℝ
  | .at y => g y
  | .within p q => meanOver H g p q

lemma cut_sub {H : ℝ} {g : ℝ → ℝ} (hg : ∀ y, IntegrableOn (fun v => g v * exp (-(H * v))) (Ioi y)) {p : ℝ} {q : EReal} (h : (p : EReal) ≤ q) :
    ∫ y in cut p q, g y * exp (-(H * y)) = beyond H g p - beyond H g q := by
  induction q with
  | bot => exact absurd h (by simp)
  | top =>
    have e : cut p ⊤ = Ioi p := by ext y; simp [cut]
    rw [e, beyond_top, sub_zero, beyond_coe]
  | coe q =>
    have hpq := EReal.coe_le_coe_iff.mp h
    have e : cut p q = Ioc p q := by ext y; simp [cut]
    rw [e, beyond_coe, beyond_coe, eq_sub_iff_add_eq, ← Ioc_union_Ioi_eq_Ioi hpq]
    refine (setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi ((hg p).mono_set Ioc_subset_Ioi_self) (hg q)).symm

lemma cut_fall {H : ℝ} (hH : 0 < H) {p : ℝ} {q : EReal} (h : (p : EReal) ≤ q) : ∫ y in cut p q, exp (-(H * y)) = fallChance H p q := by
  rw [fallChance_eq hH h]; congr 1; ext y; simp [cut]

/-- **What a row adds to `D_+`** (Theorem 6 (a)). -/
noncomputable def nearAdd (H lam : ℝ) (g : ℝ → ℝ) (row : LineRow) : ℝ := by
  classical exact
    if row.l = ⊥ then -(lam * (row.n * (fade H row.stops - fade H row.r))) else row.n * (meanOver H g row.l row.r - meanSeen H g row.seen)

/-- **`D_+` of Theorem 6 (a).** -/
noncomputable def nearSum {ι : Type*} [Fintype ι] (H lam : ℝ) (g : ℝ → ℝ) (D : ι → LineRow) : ℝ := ∑ i, nearAdd H lam g (D i)

/-! ## Members beside the limit law -/

/-- Members `(a t, b t)`, for `t` from 0 on, whose chance to live past `y`, over `c t`, is `exp (-H y) / H` less `e t` times the integral of
`g exp (-H y)` beyond `y`, and whose density over `c t` is `exp (-H y) (1 - e t g y)`, both but for less than `e t`. -/
structure Beside (L : Law) (H lam : ℝ) (g : ℝ → ℝ) where
  a : ℝ → ℝ
  b : ℝ → ℝ
  c : ℝ → ℝ
  e : ℝ → ℝ
  a_pos : ∀ t, 0 < t → 0 < a t
  c_pos : ∀ t, 0 < t → 0 < c t
  e_pos : ∀ t, 0 < t → 0 < e t
  small : Tendsto e (𝓝[>] 0) (𝓝 0)
  int : ∀ y, IntegrableOn (fun v => g v * exp (-(H * v))) (Ioi y)
  past : ∀ y : ℝ, Tendsto (fun t => ((1 - L.F (a t * y + b t)) / c t - exp (-(H * y)) / H) / e t) (𝓝[>] 0) (𝓝 (-beyond H g y))
  dens : ∀ y : ℝ, Tendsto (fun t => (L.dens (a t) (b t) y / c t - exp (-(H * y))) / e t) (𝓝[>] 0) (𝓝 (-(g y * exp (-(H * y)))))
  share : Tendsto (fun t => c t / e t) (𝓝[>] 0) (𝓝 (lam * H))

section
variable {L : Law} {H lam : ℝ} {g : ℝ → ℝ} (B : Beside L H lam g) (hH : 0 < H)
include hH

namespace Beside

omit hH in
lemma e_ev : ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < B.e t := by filter_upwards [self_mem_nhdsWithin] with t ht using B.e_pos t ht

omit hH in
lemma over_end {y : EReal} (hy : y ≠ ⊥) : Tendsto (fun t => ((1 - L.upTo (B.a t) (B.b t) y) / B.c t - fade H y / H) / B.e t) (𝓝[>] 0) (𝓝 (-beyond H g y)) := by
  induction y with
  | bot => exact absurd rfl hy
  | top => simp
  | coe y => exact B.past y

lemma chance_step {p : ℝ} {q : EReal} (h : (p : EReal) < q) : Tendsto (fun t => (log (L.chance (B.a t) (B.b t) p q / B.c t) - log (fallChance H p q)) / B.e t) (𝓝[>] 0)
    (𝓝 (-meanOver H g p q)) := by
  have hq : q ≠ ⊥ := (bot_le.trans_lt h).ne'
  have h1 := (B.over_end (EReal.coe_ne_bot p)).sub (B.over_end hq)
  have h2 := log_step (x := fun t => L.chance (B.a t) (B.b t) p q / B.c t) (fallChance_pos hH (EReal.coe_ne_bot p) h) B.e_ev B.small
    (h1.congr fun t => by simp only [Law.chance, fallChance]; ring)
  refine h2.trans_eq ?_
  rw [meanOver, cut_sub B.int h.le, cut_fall hH h.le]; congr 1; ring

/-- **One row.** -/
lemma row_step {row : LineRow} (h : Fair row) (hl : row.l = ⊥ → row.starts = ⊥) :
    Tendsto (fun t => (L.add (B.a t) (B.b t) row - fallAdd H row) / B.e t) (𝓝[>] 0) (𝓝 (nearAdd H lam g row)) := by
  obtain ⟨seen, l, r, n⟩ := row
  have hw := h.window
  have hf := h.first
  by_cases hb : l = ⊥
  · subst hb
    have h1 := hl rfl
    cases seen with
    | «at» y => exact absurd h1 (EReal.coe_ne_bot y)
    | within p q =>
      obtain rfl : p = ⊥ := h1
      have hpq : (⊥ : EReal) < q := h.range _ _ rfl
      -- the chance to live past an end, over `e`
      have key : ∀ y : EReal, y ≠ ⊥ → Tendsto (fun t => (log (L.upTo (B.a t) (B.b t) y) - log 1) / B.e t) (𝓝[>] 0) (𝓝 (-(lam * fade H y))) := fun y hy => by
        have k1 := B.over_end hy
        have k2 : Tendsto (fun t => (1 - L.upTo (B.a t) (B.b t) y) / B.c t) (𝓝[>] 0) (𝓝 (fade H y / H)) := by
          have := (k1.mul B.small).add_const (fade H y / H)
          rw [mul_zero, zero_add] at this
          exact this.congr' (B.e_ev.mono fun t ht => by field_simp; ring)
        have k3 := (k2.mul B.share).neg
        have k4 := log_step (x := fun t => L.upTo (B.a t) (B.b t) y) one_pos B.e_ev B.small (k3.congr' (by
          filter_upwards [self_mem_nhdsWithin] with t ht
          have := B.c_pos t ht; have := B.e_pos t ht
          field_simp; ring))
        refine k4.trans_eq ?_
        congr 1; field_simp
      have := ((key q hpq.ne').sub (key r hw.ne')).const_mul n
      refine (this.congr fun t => ?_).trans_eq ?_
      · simp only [Law.add, Law.seen, Law.chance, Law.upTo_bot, sub_zero, fallAdd, ite_true, log_one]; ring
      · congr 1; simp only [nearAdd, ite_true, LineRow.stops]; ring
  · obtain ⟨l, rfl⟩ : ∃ l' : ℝ, l = l' := ⟨l.toReal, (EReal.coe_toReal (hw.trans_le le_top).ne hb).symm⟩
    have w := B.chance_step hH hw
    have ev : ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < t := self_mem_nhdsWithin
    cases seen with
    | «at» y =>
      have s := log_step (x := fun t => L.dens (B.a t) (B.b t) y / B.c t) (exp_pos (-(H * y))) B.e_ev B.small (B.dens y)
      have := (s.sub w).const_mul n
      refine (this.congr' (ev.mono fun t ht => ?_)).trans_eq ?_
      · have c0 := (B.c_pos t ht).ne'
        rw [log_div (L.dens_pos (B.a_pos t ht) _ _).ne' c0, log_div (L.chance_pos (B.a_pos t ht) _ hw).ne' c0]
        simp only [Law.add, Law.seen, fallAdd, ite_eq_right hb, fallSeen]; ring
      · congr 1; simp only [nearAdd, ite_eq_right hb, meanSeen]; have := (exp_pos (-(H * y))).ne'; field_simp; ring
    | within p q =>
      have hp : p ≠ ⊥ := ((EReal.bot_lt_coe l).trans_le hf).ne'
      have hpq : p < q := h.range _ _ rfl
      obtain ⟨p, rfl⟩ : ∃ p' : ℝ, p = p' := ⟨p.toReal, (EReal.coe_toReal (hpq.trans_le le_top).ne hp).symm⟩
      have := ((B.chance_step hH hpq).sub w).const_mul n
      refine (this.congr' (ev.mono fun t ht => ?_)).trans_eq ?_
      · have c0 := (B.c_pos t ht).ne'
        rw [log_div (L.chance_pos (B.a_pos t ht) _ hpq).ne' c0, log_div (L.chance_pos (B.a_pos t ht) _ hw).ne' c0]
        simp only [Law.add, Law.seen, fallAdd, ite_eq_right hb, fallSeen]; ring
      · congr 1; simp only [nearAdd, ite_eq_right hb, meanSeen]; ring

/-- **The log-likelihood is `X_+ (H) + e D_+`, but for less than `e`.** -/
lemma lik_step {ι : Type*} [Fintype ι] {D : ι → LineRow} (hF : ∀ i, Fair (D i)) (hA : FallAllowed D) :
    Tendsto (fun t => (L.lik D (B.a t) (B.b t) - fallValue D H) / B.e t) (𝓝[>] 0) (𝓝 (nearSum H lam g D)) := by
  refine (tendsto_finsetSum Finset.univ fun i _ => B.row_step hH (hF i) (hA i)).congr fun t => ?_
  rw [Law.lik, fallValue, ← Finset.sum_sub_distrib, Finset.sum_div]

include B in
/-- So some member is above the limit if `D_+ > 0`. -/
theorem beside_above {ι : Type*} [Fintype ι] {D : ι → LineRow} (hF : ∀ i, Fair (D i)) (hA : FallAllowed D) (hD : 0 < nearSum H lam g D) :
    ∃ a b, 0 < a ∧ fallValue D H < L.lik D a b := by
  obtain ⟨t, h1, h2⟩ := (((B.lik_step hH hF hA).eventually (lt_mem_nhds hD)).and self_mem_nhdsWithin).exists
  have := (div_pos_iff_of_pos_right (B.e_pos t h2)).mp h1
  exact ⟨_, _, B.a_pos t h2, by linarith⟩

end Beside
end

/-! ## The four laws -/

section
variable {H : ℝ} (hH : 0 < H)
include hH

lemma exp_beyond (y : ℝ) : IntegrableOn (fun v => exp (-(H * v)) * exp (-(H * v))) (Ioi y) ∧ beyond H (fun v => exp (-(H * v))) y = exp (-(H * y)) ^ 2 / (2 * H) := by
  have d : ∀ x, HasDerivAt (fun x => -(exp (-(H * x)) ^ 2) / (2 * H)) (exp (-(H * x)) * exp (-(H * x))) x := fun x => by
    have := ((((hasDerivAt_id x).const_mul H).neg.exp).pow 2).neg.div_const (2 * H)
    refine this.congr_deriv ?_
    simp only [Pi.neg_apply, id]; push_cast; field_simp
  have hlim : Tendsto (fun x => -(exp (-(H * x)) ^ 2) / (2 * H)) atTop (𝓝 (-(0 ^ 2) / (2 * H))) :=
    (((tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop hH)).pow 2).neg).div_const _
  refine ⟨integrableOn_Ioi_deriv_of_nonneg' (fun x _ => d x) (fun x _ => by positivity) hlim, ?_⟩
  rw [beyond_coe, integral_Ioi_of_hasDerivAt_of_nonneg' (fun x _ => d x) (fun x _ => by positivity) hlim]; ring

lemma sq_beyond (y : ℝ) : IntegrableOn (fun v => v ^ 2 * exp (-(H * v))) (Ioi y) ∧ beyond H (fun v => v ^ 2) y = exp (-(H * y)) / H * (y ^ 2 + 2 * y / H + 2 / H ^ 2) := by
  have d : ∀ x, HasDerivAt (fun x => -(exp (-(H * x)) / H * (x ^ 2 + 2 * x / H + 2 / H ^ 2))) (x ^ 2 * exp (-(H * x))) x := fun x => by
    have h1 := ((hasDerivAt_id x).const_mul H).neg.exp.div_const H
    have h2 := (((hasDerivAt_pow 2 x).add (((hasDerivAt_id x).const_mul 2).div_const H)).add_const (2 / H ^ 2))
    refine (h1.mul h2).neg.congr_deriv ?_
    simp only [Pi.neg_apply, id, Pi.add_apply]; push_cast; field_simp; ring
  have z : ∀ n : ℕ, Tendsto (fun x : ℝ => x ^ n * exp (-(H * x))) atTop (𝓝 0) := fun n => by
    have := ((tendsto_pow_mul_exp_neg_atTop_nhds_zero n).comp (tendsto_id.const_mul_atTop hH)).const_mul ((H ^ n)⁻¹)
    rw [mul_zero] at this
    refine this.congr fun x => ?_
    simp only [Function.comp, id]; rw [mul_pow]; field_simp
  have hlim : Tendsto (fun x => -(exp (-(H * x)) / H * (x ^ 2 + 2 * x / H + 2 / H ^ 2))) atTop (𝓝 0) := by
    have := ((((z 2).const_mul H⁻¹).add ((z 1).const_mul (2 / H ^ 2))).add ((z 0).const_mul (2 / H ^ 3))).neg
    simp only [mul_zero, add_zero, neg_zero] at this
    exact this.congr fun x => by field_simp
  refine ⟨integrableOn_Ioi_deriv_of_nonneg' (fun x _ => d x) (fun x _ => by positivity) hlim, ?_⟩
  rw [beyond_coe, integral_Ioi_of_hasDerivAt_of_nonneg' (fun x _ => d x) (fun x _ => by positivity) hlim]; ring

end

/-! ### The smallest value's law: `a = t`, `a e^b = H + t` -/

/-- A small number above 0, times a number other than 0, is a small number other than 0. -/
lemma small_times {k : ℝ} (hk : k ≠ 0) : Tendsto (fun t : ℝ => t * k) (𝓝[>] 0) (𝓝[≠] 0) := by
  refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
  · have : Tendsto (fun t : ℝ => t * k) (𝓝 0) (𝓝 (0 * k)) := (by fun_prop : Continuous fun t : ℝ => t * k).tendsto 0
    rw [zero_mul] at this; exact this.mono_left nhdsWithin_le_nhds
  · filter_upwards [self_mem_nhdsWithin] with t (ht : 0 < t) using mul_ne_zero ht.ne' hk

lemma small_id : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := tendsto_nhdsWithin_of_tendsto_nhds tendsto_id

/-- `((e^(t y) - 1) / t - y) / t` tends to `y² / 2`. -/
lemma growth_step (y : ℝ) : Tendsto (fun t : ℝ => ((exp (t * y) - 1) / t - y) / t) (𝓝[>] 0) (𝓝 (y ^ 2 / 2)) := by
  rcases eq_or_ne y 0 with rfl | hy
  · simp
  · refine (((exp_second.comp (small_times hy)).const_mul (y ^ 2)).congr' ?_).trans_eq (by congr 1; ring)
    filter_upwards [self_mem_nhdsWithin] with t (ht : 0 < t)
    simp only [Function.comp]; field_simp

lemma ev_pos : ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < t := self_mem_nhdsWithin

/-- The hazard of the smallest value's law up to `y`, from 0 on. -/
lemma power_haz {H : ℝ} (y : ℝ) : Tendsto (fun t : ℝ => (-((H + t) * ((exp (t * y) - 1) / t)) - -(H * y)) / t) (𝓝[>] 0) (𝓝 (-(H * (y ^ 2 / 2) + y))) := by
  have h := growth_step y
  have h1 : Tendsto (fun t : ℝ => (exp (t * y) - 1) / t) (𝓝[>] 0) (𝓝 y) := by
    have := (h.mul small_id).add_const y
    rw [mul_zero, zero_add] at this
    exact this.congr' (ev_pos.mono fun t ht => by field_simp; ring)
  refine ((h.const_mul H).add h1).neg.congr' (ev_pos.mono fun t ht => ?_)
  field_simp; ring

section
variable {H : ℝ} (hH : 0 < H)
include hH

lemma smallest_past {t : ℝ} (ht : 0 < t) (y : ℝ) : exp (t * y + log ((H + t) / t)) = (H + t) / t + (H + t) * ((exp (t * y) - 1) / t) := by
  have : 0 < H + t := add_pos hH ht
  rw [exp_add, exp_log (by positivity)]; field_simp; ring

lemma smallest_over (y : ℝ) : Tendsto (fun t => ((1 - smallest.F (t * y + log ((H + t) / t))) / ((H + t) * exp (-((H + t) / t))) - exp (-(H * y)) / H) / (t * H / 2)) (𝓝[>] 0)
    (𝓝 (-(exp (-(H * y)) / H * (y ^ 2 + 2 * y / H + 2 / H ^ 2)))) := by
  have l : Tendsto (fun t : ℝ => (-log (H + t) - -log H) / t) (𝓝[>] 0) (𝓝 (-H⁻¹)) := by
    have d : HasDerivAt (fun t : ℝ => -log (H + t)) (-H⁻¹) 0 := by
      have := (((hasDerivAt_id (0 : ℝ)).const_add H).log (by simpa using hH.ne')).neg
      refine this.congr_deriv ?_; simp
    have s := (hasDerivAt_iff_tendsto_slope.mp d).mono_left (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t ht => ne_of_gt ht))
    refine s.congr fun t => ?_
    simp only [slope_def_field, add_zero, sub_zero]
  have k := exp_step (x := fun t : ℝ => -((H + t) * ((exp (t * y) - 1) / t)) + -log (H + t)) (x0 := -(H * y) + -log H) (e := fun t => t) ev_pos small_id
    (((power_haz (H := H) y).add l).congr fun t => by ring)
  have e0 : exp (-(H * y) + -log H) = exp (-(H * y)) / H := by rw [exp_add, exp_neg (log H), exp_log hH]; rfl
  rw [e0] at k
  refine ((k.div_const (H / 2)).congr' (ev_pos.mono fun t ht => ?_)).trans_eq (by congr 1; field_simp; ring)
  have p : 0 < H + t := add_pos hH ht
  have e1 : exp (-((H + t) * ((exp (t * y) - 1) / t)) + -log (H + t)) = (1 - smallest.F (t * y + log ((H + t) / t))) / ((H + t) * exp (-((H + t) / t))) := by
    simp only [smallest, sub_sub_cancel]
    rw [smallest_past hH ht, exp_add, exp_neg (log (H + t)), exp_log p, neg_add, exp_add]
    have := exp_pos (-((H + t) / t)); field_simp
  rw [e1]; field_simp

lemma smallest_dens (y : ℝ) : Tendsto (fun t => (smallest.dens t (log ((H + t) / t)) y / ((H + t) * exp (-((H + t) / t))) - exp (-(H * y))) / (t * H / 2)) (𝓝[>] 0)
    (𝓝 (-(y ^ 2 * exp (-(H * y))))) := by
  have k := exp_step (x := fun t : ℝ => -((H + t) * ((exp (t * y) - 1) / t)) + t * y) (x0 := -(H * y)) (e := fun t => t) ev_pos small_id
    (((power_haz (H := H) y).add_const y).congr' (ev_pos.mono fun t ht => by field_simp; ring))
  refine ((k.div_const (H / 2)).congr' (ev_pos.mono fun t ht => ?_)).trans_eq (by congr 1; field_simp; ring)
  have p : 0 < H + t := add_pos hH ht
  have e1 : exp (-((H + t) * ((exp (t * y) - 1) / t)) + t * y) = smallest.dens t (log ((H + t) / t)) y / ((H + t) * exp (-((H + t) / t))) := by
    simp only [Law.dens, smallest]
    rw [smallest_past hH ht, neg_add, exp_add (-((H + t) / t)), exp_add _ (t * y)]
    have h2 : (H + t) / t + (H + t) * ((exp (t * y) - 1) / t) = (H + t) / t * exp (t * y) := by field_simp; ring
    rw [h2]
    have := exp_pos (-((H + t) / t)); field_simp
  rw [e1]; field_simp

lemma smallest_share : Tendsto (fun t => (H + t) * exp (-((H + t) / t)) / (t * H / 2)) (𝓝[>] 0) (𝓝 (0 * H)) := by
  rw [zero_mul]
  have up : Tendsto (fun t : ℝ => 4 * (H + t) / H ^ 3 * t) (𝓝[>] 0) (𝓝 0) := by
    have : Tendsto (fun t : ℝ => 4 * (H + t) / H ^ 3 * t) (𝓝 0) (𝓝 (4 * (H + 0) / H ^ 3 * 0)) := (by fun_prop : Continuous fun t : ℝ => 4 * (H + t) / H ^ 3 * t).tendsto 0
    rw [mul_zero] at this; exact this.mono_left nhdsWithin_le_nhds
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds up (ev_pos.mono fun t ht => ?_) (ev_pos.mono fun t ht => ?_)
  · have : 0 < H + t := add_pos hH ht
    positivity
  · have p : 0 < H + t := add_pos hH ht
    have k1 := quadratic_le_exp_of_nonneg (show 0 ≤ (H + t) / t by positivity)
    have k2 : (H / t) ^ 2 / 2 ≤ exp ((H + t) / t) := by
      have : H / t ≤ (H + t) / t := by gcongr; linarith
      have h0 : 0 ≤ H / t := by positivity
      nlinarith
    have k3 : exp (-((H + t) / t)) ≤ 2 * t ^ 2 / H ^ 2 := by
      rw [exp_neg, inv_le_comm₀ (exp_pos _) (by positivity)]
      refine le_trans (le_of_eq ?_) k2; field_simp
    calc (H + t) * exp (-((H + t) / t)) / (t * H / 2) ≤ (H + t) * (2 * t ^ 2 / H ^ 2) / (t * H / 2) := by gcongr
      _ = _ := by field_simp; ring
end

/-! ### The normal law: `a = t`, `a b = H` -/

/-- How far the chance beyond `z` is from `bell z / z`. -/
noncomputable def lag (z : ℝ) : ℝ := z ^ 3 * (1 / z - tailN z / bell z)

lemma lag_tends : Tendsto lag atTop (𝓝 1) := by
  have low : Tendsto (fun z : ℝ => 1 - 3 / z ^ 2) atTop (𝓝 1) := by
    have := (tendsto_const_nhds (x := (3 : ℝ))).div_atTop (tendsto_pow_atTop (α := ℝ) (two_ne_zero))
    simpa using this.const_sub 1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' low tendsto_const_nhds ?_ ?_ <;> filter_upwards [eventually_gt_atTop 0] with z hz
  · obtain ⟨-, -, h⟩ := tailN_far hz
    have b := bell_pos z
    have h1 : tailN z / bell z ≤ 1 / z - 1 / z ^ 3 + 3 / z ^ 5 := by rw [div_le_iff₀ b]; linarith
    have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ z ^ 3)
    have e : z ^ 3 * (1 / z - 1 / z ^ 3 + 3 / z ^ 5) = z ^ 2 - 1 + 3 / z ^ 2 := by field_simp
    have e2 : lag z = z ^ 2 - z ^ 3 * (tailN z / bell z) := by unfold lag; field_simp
    rw [e2]; linarith
  · obtain ⟨h, -, -⟩ := tailN_far hz
    have b := bell_pos z
    have h1 : 1 / z - 1 / z ^ 3 ≤ tailN z / bell z := by rw [le_div_iff₀ b]; linarith
    have h2 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ z ^ 3)
    have e : z ^ 3 * (1 / z - 1 / z ^ 3) = z ^ 2 - 1 := by field_simp
    have e2 : lag z = z ^ 2 - z ^ 3 * (tailN z / bell z) := by unfold lag; field_simp
    rw [e2]; linarith

section
variable {H : ℝ}

lemma normal_past {t : ℝ} (ht : 0 < t) (y : ℝ) : bell (t * y + H / t) / bell (H / t) = exp (-(H * y)) * exp (-(t ^ 2 / 2 * y ^ 2)) := by
  rw [bell, bell, ← exp_sub, ← exp_add]; congr 1; field_simp; ring

/-- `(exp (-e y²) - 1) / e` with `e = t² / 2`. -/
lemma normal_exp_step (y : ℝ) : Tendsto (fun t : ℝ => (exp (-(t ^ 2 / 2 * y ^ 2)) - 1) / (t ^ 2 / 2)) (𝓝[>] 0) (𝓝 (-y ^ 2)) := by
  have sm : Tendsto (fun t : ℝ => t ^ 2 / 2) (𝓝[>] 0) (𝓝 0) := by
    have : Tendsto (fun t : ℝ => t ^ 2 / 2) (𝓝 0) (𝓝 (0 ^ 2 / 2)) := (by fun_prop : Continuous fun t : ℝ => t ^ 2 / 2).tendsto 0
    norm_num at this; exact this.mono_left nhdsWithin_le_nhds
  have := exp_step (x := fun t : ℝ => -(t ^ 2 / 2 * y ^ 2)) (x0 := 0) (e := fun t => t ^ 2 / 2) (x1 := -y ^ 2) (ev_pos.mono fun t ht => by positivity) sm
    ((tendsto_const_nhds (x := -y ^ 2)).congr' (ev_pos.mono fun t ht => by field_simp; ring))
  simpa using this

variable (hH : 0 < H)
include hH

lemma normal_over (y : ℝ) : Tendsto (fun t => ((1 - normal.F (t * y + H / t)) / (t * normal.f (H / t)) - exp (-(H * y)) / H) / (t ^ 2 / 2)) (𝓝[>] 0)
    (𝓝 (-(exp (-(H * y)) / H * (y ^ 2 + 2 * y / H + 2 / H ^ 2)))) := by
  have t0 := small_id
  have v : Tendsto (fun t : ℝ => H + t ^ 2 * y) (𝓝[>] 0) (𝓝 H) := by simpa using ((t0.pow 2).mul_const y).const_add H
  have far : Tendsto (fun t : ℝ => t * y + H / t) (𝓝[>] 0) atTop :=
    (t0.mul_const y).add_atTop ((tendsto_inv_nhdsGT_zero).const_mul_atTop hH)
  have r := lag_tends.comp far
  have ex : Tendsto (fun t : ℝ => exp (-(t ^ 2 / 2 * y ^ 2))) (𝓝[>] 0) (𝓝 1) := by
    have : Tendsto (fun t : ℝ => exp (-(t ^ 2 / 2 * y ^ 2))) (𝓝 0) (𝓝 (exp (-(0 ^ 2 / 2 * y ^ 2)))) := (by fun_prop : Continuous fun t : ℝ => exp (-(t ^ 2 / 2 * y ^ 2))).tendsto 0
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div, zero_mul, neg_zero, exp_zero] at this
    exact this.mono_left nhdsWithin_le_nhds
  have k1 := (normal_exp_step y).mul (v.inv₀ hH.ne')
  have k2 : Tendsto (fun t : ℝ => -(2 * y) / (H * (H + t ^ 2 * y))) (𝓝[>] 0) (𝓝 (-(2 * y) / (H * H))) := tendsto_const_nhds.div (v.const_mul H) (mul_pos hH hH).ne'
  have k3 := ((ex.mul r).const_mul 2).div (v.pow 3) (pow_ne_zero 3 hH.ne')
  have k := ((k1.add k2).sub k3).const_mul (exp (-(H * y)))
  have vp : ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < H + t ^ 2 * y := v.eventually (lt_mem_nhds hH)
  refine (k.congr' ?_).trans_eq (by congr 1; field_simp; ring)
  filter_upwards [ev_pos, vp] with t ht hv
  have hz : t * y + H / t = (H + t ^ 2 * y) / t := by field_simp; ring
  have zp : 0 < t * y + H / t := by rw [hz]; positivity
  have b0 := bell_pos (H / t)
  have b1 := bell_pos (t * y + H / t)
  have e1 : tailN (t * y + H / t) = bell (t * y + H / t) * (1 / (t * y + H / t) - lag (t * y + H / t) / (t * y + H / t) ^ 3) := by
    unfold lag; generalize t * y + H / t = z at *; field_simp; ring
  have e2 : (1 - normal.F (t * y + H / t)) / (t * normal.f (H / t)) = bell (t * y + H / t) / bell (H / t) * ((1 / (t * y + H / t) - lag (t * y + H / t) / (t * y + H / t) ^ 3) / t) := by
    have : 1 - normal.F (t * y + H / t) = tailN (t * y + H / t) / allArea := by simp only [normal, tailN]; have := allArea_pos.ne'; field_simp
    rw [this, e1]; simp only [normal]; have := allArea_pos.ne'; field_simp
  rw [e2, normal_past ht y]
  simp only [Function.comp, Pi.div_apply]
  generalize lag (t * y + H / t) = R
  rw [hz]
  generalize exp (-(t ^ 2 / 2 * y ^ 2)) = X
  have hv' := hv.ne'
  rw [← sub_eq_zero]
  have : ∀ v : ℝ, v ≠ 0 → exp (-(H * y)) * ((X - 1) / (t ^ 2 / 2) * v⁻¹ + -((v - H) / t ^ 2 * 2) / (H * v) - 2 * (X * R) / v ^ 3) -
      (exp (-(H * y)) * X * ((1 / (v / t) - R / (v / t) ^ 3) / t) - exp (-(H * y)) / H) / (t ^ 2 / 2) = 0 := fun v hv => by field_simp; ring
  have k := this _ hv'
  rwa [show (H + t ^ 2 * y - H) / t ^ 2 * 2 = 2 * y by field_simp; ring] at k

omit hH in
lemma normal_dens (y : ℝ) : Tendsto (fun t => (normal.dens t (H / t) y / (t * normal.f (H / t)) - exp (-(H * y))) / (t ^ 2 / 2)) (𝓝[>] 0) (𝓝 (-(y ^ 2 * exp (-(H * y))))) := by
  refine (((normal_exp_step y).const_mul (exp (-(H * y)))).congr' (ev_pos.mono fun t ht => ?_)).trans_eq (by congr 1; ring)
  have b0 := bell_pos (H / t)
  have : normal.dens t (H / t) y / (t * normal.f (H / t)) = bell (t * y + H / t) / bell (H / t) := by
    simp only [Law.dens, normal]; have := allArea_pos.ne'; field_simp
  rw [this, normal_past ht y]; ring

lemma normal_share : Tendsto (fun t => t * normal.f (H / t) / (t ^ 2 / 2)) (𝓝[>] 0) (𝓝 (0 * H)) := by
  rw [zero_mul]
  have up : Tendsto (fun t : ℝ => 4 / (H ^ 2 * allArea) * t) (𝓝[>] 0) (𝓝 0) := by simpa using small_id.const_mul (4 / (H ^ 2 * allArea))
  have A := allArea_pos
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds up (ev_pos.mono fun t ht => ?_) (ev_pos.mono fun t ht => ?_)
  · have := normal.pos (H / t); positivity
  · have k : bell (H / t) ≤ 2 * t ^ 2 / H ^ 2 := by
      have k1 := add_one_le_exp ((H / t) ^ 2 / 2)
      rw [bell, show -(H / t) ^ 2 / 2 = -((H / t) ^ 2 / 2) by ring, exp_neg, inv_le_comm₀ (exp_pos _) (by positivity)]
      refine le_trans (le_of_eq ?_) ((le_add_of_nonneg_right zero_le_one).trans k1); field_simp
    simp only [normal]
    calc t * (bell (H / t) / allArea) / (t ^ 2 / 2) ≤ t * (2 * t ^ 2 / H ^ 2 / allArea) / (t ^ 2 / 2) := by gcongr
      _ = _ := by field_simp; ring

/-- The normal law: `a b = H`, and `e = a² / 2`. -/
noncomputable def besideNormal : Beside normal H 0 fun v => v ^ 2 where
  a t := t
  b t := H / t
  c t := t * normal.f (H / t)
  e t := t ^ 2 / 2
  a_pos _ ht := ht
  c_pos _ ht := mul_pos ht (normal.pos _)
  e_pos _ ht := by positivity
  small := by
    have := (small_id.pow 2).div_const 2
    simpa using this
  int y := (sq_beyond hH y).1
  past y := by rw [(sq_beyond hH y).2]; exact normal_over hH y
  dens y := normal_dens y
  share := normal_share hH

end

section
variable {H : ℝ} (hH : 0 < H)
include hH

/-- The logistic law: `a = H`, and `e = 2 exp (-b)`. -/
noncomputable def besideLogistic : Beside logistic H (1 / 2) fun v => exp (-(H * v)) where
  a _ := H
  b t := -log t
  c t := H * t
  e t := 2 * t
  a_pos _ _ := hH
  c_pos _ ht := mul_pos hH ht
  e_pos _ ht := by positivity
  small := by simpa using (tendsto_nhdsWithin_of_tendsto_nhds (tendsto_id (α := ℝ) (x := 𝓝 0))).const_mul 2
  int y := (exp_beyond hH y).1
  past y := by
    rw [(exp_beyond hH y).2]
    have Ep := exp_pos (-(H * y))
    have c : ContinuousAt (fun t : ℝ => -(exp (-(H * y)) ^ 2 / (2 * H * (1 + t * exp (-(H * y)))))) 0 := by
      have : 2 * H * (1 + (0:ℝ) * exp (-(H * y))) ≠ 0 := by simp [hH.ne']
      fun_prop (disch := assumption)
    refine ((c.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_).trans_eq (by simp)
    filter_upwards [self_mem_nhdsWithin] with t (ht : 0 < t)
    have e1 : exp (-(H * y + -log t)) = t * exp (-(H * y)) := by rw [neg_add, neg_neg, exp_add, exp_log ht]; ring
    have p : 0 < 1 + t * exp (-(H * y)) := by positivity
    simp only [logistic, e1]
    generalize exp (-(H * y)) = E at *
    field_simp; ring
  dens y := by
    have Ep := exp_pos (-(H * y))
    have c : ContinuousAt (fun t : ℝ => -(exp (-(H * y)) * (2 * exp (-(H * y)) + t * exp (-(H * y)) ^ 2) / (2 * (1 + t * exp (-(H * y))) ^ 2))) 0 := by
      have : 2 * (1 + (0:ℝ) * exp (-(H * y))) ^ 2 ≠ 0 := by simp
      fun_prop (disch := assumption)
    refine ((c.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_).trans_eq (by simp; ring)
    filter_upwards [self_mem_nhdsWithin] with t (ht : 0 < t)
    have e1 : exp (-(H * y + -log t)) = t * exp (-(H * y)) := by rw [neg_add, neg_neg, exp_add, exp_log ht]; ring
    have p : 0 < 1 + t * exp (-(H * y)) := by positivity
    simp only [Law.dens, logistic, e1]
    generalize exp (-(H * y)) = E at *
    field_simp; ring
  share := by
    refine (tendsto_const_nhds (x := 1 / 2 * H)).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t (ht : 0 < t)
    field_simp

/-- The largest value's: `a = H`, and `e = exp (-b)`. -/
noncomputable def besideLargest : Beside largest H 1 fun v => exp (-(H * v)) where
  a _ := H
  b t := -log t
  c t := H * t
  e t := t
  a_pos _ _ := hH
  c_pos _ ht := mul_pos hH ht
  e_pos _ ht := ht
  small := tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
  int y := (exp_beyond hH y).1
  past y := by
    rw [(exp_beyond hH y).2]
    have Ep := exp_pos (-(H * y))
    have k : Tendsto (fun t : ℝ => -(exp (-(H * y)) * t)) (𝓝[>] 0) (𝓝[≠] 0) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
      · have : Tendsto (fun t : ℝ => -(exp (-(H * y)) * t)) (𝓝 0) (𝓝 (-(exp (-(H * y)) * 0))) := (by fun_prop : Continuous fun t : ℝ => -(exp (-(H * y)) * t)).tendsto 0
        rw [mul_zero, neg_zero] at this; exact this.mono_left nhdsWithin_le_nhds
      · filter_upwards [self_mem_nhdsWithin] with t (ht : 0 < t) using (neg_neg_of_pos (mul_pos Ep ht)).ne
    refine (((exp_second.comp k).const_mul (-(exp (-(H * y)) ^ 2 / H))).congr' ?_).trans_eq (by congr 1; ring)
    filter_upwards [self_mem_nhdsWithin] with t (ht : 0 < t)
    have e1 : exp (-(H * y + -log t)) = exp (-(H * y)) * t := by rw [neg_add, neg_neg, exp_add, exp_log ht]
    simp only [largest, e1, Function.comp]
    generalize exp (-(H * y)) = E at *
    generalize exp (-(E * t)) = X
    field_simp; ring
  dens y := by
    have Ep := exp_pos (-(H * y))
    have d : HasDerivAt (fun t : ℝ => exp (-(H * y)) * exp (-(exp (-(H * y)) * t))) (-(exp (-(H * y)) * exp (-(H * y)))) 0 := by
      have := ((((hasDerivAt_id (0 : ℝ)).const_mul (exp (-(H * y)))).neg).exp).const_mul (exp (-(H * y)))
      refine this.congr_deriv ?_; simp
    have s := (hasDerivAt_iff_tendsto_slope.mp d).mono_left (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t ht => ne_of_gt ht))
    refine s.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t (ht : 0 < t)
    have e1 : exp (-(H * y + -log t)) = exp (-(H * y)) * t := by rw [neg_add, neg_neg, exp_add, exp_log ht]
    simp only [Law.dens, largest, e1, slope_def_field, mul_zero, neg_zero, exp_zero, mul_one, sub_zero]
    congr 2; field_simp
  share := by
    refine (tendsto_const_nhds (x := 1 * H)).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t (ht : 0 < t)
    field_simp

/-- The smallest value's: `a e^b = H + a`, and `e = a H / 2`. -/
noncomputable def besideSmallest : Beside smallest H 0 fun v => v ^ 2 where
  a t := t
  b t := log ((H + t) / t)
  c t := (H + t) * exp (-((H + t) / t))
  e t := t * H / 2
  a_pos _ ht := ht
  c_pos _ ht := by have := add_pos hH ht; positivity
  e_pos _ ht := by positivity
  small := by
    have : Tendsto (fun t : ℝ => t * H / 2) (𝓝 0) (𝓝 (0 * H / 2)) := (by fun_prop : Continuous fun t : ℝ => t * H / 2).tendsto 0
    rw [zero_mul, zero_div] at this; exact this.mono_left nhdsWithin_le_nhds
  int y := (sq_beyond hH y).1
  past y := by
    rw [(sq_beyond hH y).2]
    exact smallest_over hH y
  dens y := smallest_dens hH y
  share := smallest_share hH

end

/-! ## Theorem 6 (a) -/

/-- The `λ` of the page. -/
noncomputable def pull : Family → ℝ
  | .normal => 0
  | .logistic => 1 / 2
  | .smallest => 0
  | .largest => 1

/-- The `g` of the page. -/
noncomputable def look (H : ℝ) : Family → ℝ → ℝ
  | .normal => fun y => y ^ 2
  | .logistic => fun y => exp (-(H * y))
  | .smallest => fun y => y ^ 2
  | .largest => fun y => exp (-(H * y))

/-- For each of the four laws there are such members. -/
noncomputable def beside {H : ℝ} (hH : 0 < H) : ∀ F : Family, Beside F.law H (pull F) (look H F)
  | .normal => besideNormal hH
  | .logistic => besideLogistic hH
  | .smallest => besideSmallest hH
  | .largest => besideLargest hH

/-- The family of the mirror image. -/
def turned : Family → Family
  | .normal => .normal
  | .logistic => .logistic
  | .smallest => .largest
  | .largest => .smallest

lemma turned_law : ∀ F : Family, (turned F).law = F.law.flip
  | .normal => TruncatedRates.normal_flip.symm
  | .logistic => logistic_flip.symm
  | .smallest => TruncatedRates.largest_eq
  | .largest => largest_flip.symm

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- **Theorem 6 (a)** of truncated.rst. If the highest limit is that of the law `exp (-H y)`, and `D_+ > 0`, there is a highest point. -/
theorem best_beside_fall (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D) {H : ℝ} (hH : 0 < H) (hA : FallAllowed D)
    (hB : limitTop D = (fallValue D H : ℝ)) (h : 0 < nearSum H (pull F) (look H F) D) : F.law.HasBest D := by
  obtain ⟨a, b, ha, k⟩ := (beside hH F).beside_above hH (fun i => (hD.legal i).fair) hA h
  exact (best_iff_limits F hF hD hN).mpr ⟨a, b, ha, by rw [hB]; exact EReal.coe_le_coe_iff.mpr k.le⟩

/-- **Theorem 6 (a), the mirror image**: the highest limit is that of a law that rises, `X_- (H)`. -/
theorem best_beside_rise (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D) {H : ℝ} (hH : 0 < H) (hA : FallAllowed (mirror D))
    (hB : limitTop D = (fallValue (mirror D) H : ℝ)) (h : 0 < nearSum H (pull (turned F)) (look H (turned F)) (mirror D)) : F.law.HasBest D := by
  obtain ⟨a, b, ha, k⟩ := (beside hH (turned F)).beside_above hH (fun i => ((hD.legal i).fair).flip) hA h
  have e := lik_mirror (L := F.law) (D := D) a (-b)
  rw [neg_neg, ← turned_law] at e
  exact (best_iff_limits F hF hD hN).mpr ⟨a, -b, ha, by rw [hB, ← e]; exact EReal.coe_le_coe_iff.mpr k.le⟩

end Surpyval.TruncatedBestNear

#print axioms Surpyval.TruncatedBestNear.best_beside_fall
#print axioms Surpyval.TruncatedBestNear.best_beside_rise
