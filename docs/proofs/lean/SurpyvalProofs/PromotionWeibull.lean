import SurpyvalProofs.PromotionFour

/-!
# PromotionTime with a Weibull F₀: at a given shape

Theorem 23 (a) of `docs/proofs/counts.rst`. With the shape `b`, the scale `α`, `q = α^(-b)`, `κ = log(θ q)` and `w = x^b` the hazard is that of an Exponential `F₀` in the unit `u = x^b` of age.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.PromotionWeibull

open PromotionHazard PromotionRows PromotionEdge PromotionExists PromotionFour LimitedShareOnePeak LimitedShareOwn LimitedShareFamilies LimitedShareFamiliesMore

variable {rows : List PRow}

/-- `∫_0^w e^(-q u) du`. -/
noncomputable def expInt (q w : ℝ) : ℝ := ∫ u in Ioc 0 w, exp (-(q * u))

/-- The page's `L(κ, q; b)`, for `q ≥ 0`: at `q = 0` the law is a Weibull, which is no member. -/
noncomputable def WLik (rows : List PRow) (b κ q : ℝ) : ℝ :=
  (rows.map fun r => r.n * ((if r.failed then log b + (b - 1) * log r.x + (κ - q * r.x ^ b) else 0) - exp κ * expInt q (r.x ^ b))).sum

/-- The density of a Weibull with the scale `alpha` and the shape `b`. -/
noncomputable def weibDens (alpha b x : ℝ) : ℝ := b / alpha * (x / alpha) ^ (b - 1) * exp (-(x / alpha) ^ b)

/-! ## Members -/

lemma expInt_eq {q w : ℝ} (hq : q ≠ 0) (hw : 0 ≤ w) : expInt q w = (1 - exp (-(q * w))) / q := by
  unfold expInt
  rw [← intervalIntegral.integral_of_le hw]
  have : ∀ u ∈ uIcc 0 w, HasDerivAt (fun u : ℝ => -exp (-(q * u)) / q) (exp (-(q * u))) u := fun u _ => by
    have h := (((hasDerivAt_id u).const_mul q).fun_neg.exp).fun_neg.div_const q
    refine h.congr_deriv ?_; simp only [id]; field_simp
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt this ((by fun_prop : Continuous fun u : ℝ => exp (-(q * u))).intervalIntegrable _ _)]
  simp only [mul_zero, neg_zero, exp_zero]; ring

lemma weib_chance {alpha b x : ℝ} (ha : 0 < alpha) (hb : 0 < b) (hx : 0 < x) : chanceBy (weibDens alpha b) x = 1 - exp (-(x / alpha) ^ b) := by
  have dG : ∀ u, 0 < u → HasDerivAt (fun u : ℝ => 1 - exp (-(u / alpha) ^ b)) (weibDens alpha b u) u := fun u hu => by
    have h1 : HasDerivAt (fun u : ℝ => u / alpha) (1 / alpha) u := (hasDerivAt_id u).div_const alpha
    have h2 := (((h1.rpow_const (p := b) (Or.inl (div_pos hu ha).ne')).fun_neg.exp).const_sub 1)
    refine h2.congr_deriv ?_; unfold weibDens; ring
  have cont : ContinuousOn (fun u : ℝ => 1 - exp (-(u / alpha) ^ b)) (Icc 0 x) :=
    (continuous_const.sub (((continuous_id.div_const alpha).rpow_const fun _ => Or.inr hb.le).neg.rexp)).continuousOn
  have pos : ∀ u, 0 < u → 0 ≤ weibDens alpha b u := fun u hu => by unfold weibDens; have := rpow_nonneg (div_pos hu ha).le (b - 1); positivity
  have hint : IntervalIntegrable (weibDens alpha b) volume 0 x := by
    refine intervalIntegral.intervalIntegrable_deriv_of_nonneg (by rwa [uIcc_of_le hx.le]) (fun u hu => dG u ?_) fun u hu => pos u ?_
    · rw [min_eq_left hx.le] at hu; exact hu.1
    · rw [min_eq_left hx.le] at hu; exact hu.1
  unfold chanceBy
  rw [← intervalIntegral.integral_of_le hx.le, intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le hx.le cont (fun u hu => dG u hu.1) hint]
  simp [zero_rpow hb.ne']

/-- **The log-likelihood of `PromotionTime` with a Weibull `F₀`** is the page's `L`. -/
lemma weib_promo (h : FromNew rows) {θ alpha b : ℝ} (hθ : 0 < θ) (ha : 0 < alpha) (hb : 0 < b) : promoLik rows θ (weibDens alpha b) = WLik rows b (log (θ * alpha ^ (-b))) (alpha ^ (-b)) := by
  have q0 : 0 < alpha ^ (-b) := rpow_pos_of_pos ha _
  unfold promoLik WLik
  refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
  obtain ⟨l0, l1, -⟩ := h.1 r hr
  have x0 : 0 < r.x := l0.trans_lt l1
  have w0 : 0 < r.x ^ b := rpow_pos_of_pos x0 _
  have e0 : chanceBy (weibDens alpha b) r.e = 0 := by rw [h.2 r hr]; unfold chanceBy; simp
  have ew : (r.x / alpha) ^ b = alpha ^ (-b) * r.x ^ b := by rw [div_rpow x0.le ha.le, rpow_neg ha.le]; field_simp
  rw [e0, mul_zero, neg_zero, exp_zero, log_one, sub_zero, weib_chance ha hb x0, exp_log (mul_pos hθ q0), expInt_eq q0.ne' w0.le, ew]
  have cut : θ * alpha ^ (-b) * ((1 - exp (-(alpha ^ (-b) * r.x ^ b))) / alpha ^ (-b)) = θ * (1 - exp (-(alpha ^ (-b) * r.x ^ b))) := by field_simp
  rw [cut]
  by_cases hf : r.failed = true
  · have dens : θ * weibDens alpha b r.x = b * r.x ^ (b - 1) * (θ * alpha ^ (-b)) * exp (-(alpha ^ (-b) * r.x ^ b)) := by
      unfold weibDens; rw [ew, div_rpow x0.le ha.le, rpow_neg ha.le, rpow_sub_one ha.ne']; field_simp
    simp only [hf, ite_true]
    rw [dens, log_mul (by have := rpow_pos_of_pos x0 (b - 1); positivity) (exp_pos _).ne', log_mul (by have := rpow_pos_of_pos x0 (b - 1); positivity) (exp_pos _).ne', log_mul (by have := rpow_pos_of_pos x0 (b - 1); positivity) (by positivity), log_mul hb.ne' (rpow_pos_of_pos x0 _).ne', log_rpow x0, log_exp, log_exp]; ring
  · simp only [Bool.not_eq_true] at hf
    simp only [hf, Bool.false_eq_true, ite_false, one_mul, log_exp]; ring

/-! ## The Exponential in the unit `x^b` -/

lemma exp_X : expFam.X = Ioi 0 := rfl

/-- The Exponential: `t = (κ, -q)`. -/
def expK : Set (Option (Fin 1) → ℝ) := {t | t (some 0) ≤ 0}

lemma exp_haz (t : Option (Fin 1) → ℝ) {u : ℝ} (hu : 0 < u) : (hazOf expFam exp_X).v t u = t none + t (some 0) * u := by
  rw [← log_exp ((hazOf expFam exp_X).v t u), haz_exp hu]; unfold ExpFam.raw; rw [Fin.sum_univ_one]
  change log (exp (t none) * (1 * exp (t (some 0) * u))) = _
  rw [one_mul, ← exp_add, log_exp]

lemma exp_step {t : Option (Fin 1) → ℝ} {f : ℝ → ℝ} (hf : ContinuousOn f (Ioi 0)) (h0 : t (some 0) ≤ 0) {x B : ℝ} (hle : ∀ u, 0 < u → u ≤ x → 0 ≤ f u ∧ f u ≤ B) : IntegrableOn (fun u => exp ((hazOf expFam exp_X).v t u) * f u) (Ioc 0 x) := by
  refine int_of_bdd ((cont_v t).rexp.mul hf) (B := exp (t none) * B) fun u hu hux => ?_
  obtain ⟨f0, f1⟩ := hle u hu hux
  change |exp ((hazOf expFam exp_X).v t u) * f u| ≤ _
  rw [abs_of_nonneg (mul_nonneg (exp_pos _).le f0), exp_haz t hu]
  exact mul_le_mul (exp_le_exp.mpr (by nlinarith)) f1 f0 (exp_pos _).le

lemma exp_edge_int {t : Option (Fin 1) → ℝ} (h0 : t (some 0) ≤ 0) (x : ℝ) : IntegrableOn (fun u => exp ((hazOf expFam exp_X).v t u)) (Ioc 0 x) := by
  have := exp_step (f := fun _ => 1) continuousOn_const h0 (x := x) (B := 1) fun _ _ _ => ⟨zero_le_one, le_rfl⟩
  simpa only [mul_one] using this

lemma exp_edge : EdgeFam expFam exp_X expK 0 (fun _ => True) AtOneAge := by
  have half : ∀ i : Option (Fin 1), Continuous fun t : Option (Fin 1) → ℝ => t i := fun i => continuous_apply i
  have dt : ∀ (δ : Option (Fin 1) → ℝ) u, dot (hazOf expFam exp_X) δ u = δ none + δ (some 0) * u := fun δ u => by unfold dot; rw [Fintype.sum_option, Fin.sum_univ_one]; change δ none * 1 + _ = _; rw [mul_one]; rfl
  refine ⟨isClosed_le (half _) continuous_const, fun x hx y hy a b ha hb _ => add_nonpos (mul_nonpos_of_nonneg_of_nonpos ha hx) (mul_nonpos_of_nonneg_of_nonpos hb hy), fun t ht => ht, fun t ht => ⟨(le_of_lt ht : t (some 0) ≤ 0), ht⟩, ⟨fun _ => -1, ?_⟩, fun t ht x hx hi => ?_, fun t ht _ _ x => exp_edge_int ht x, ?_, fun t ht h0' _ o ho σ hσ => ?_, fun t ht h0' _ => ?_⟩
  · change (-1 : ℝ) < 0; norm_num
  · have ht : t (some 0) ≤ 0 := ht
    exact ht.lt_or_eq.imp id fun h => ⟨h, trivial⟩
  · refine ⟨fun _ => 0, show (0 : ℝ) ≤ 0 from le_rfl, rfl, trivial, fun δ hδ hray A hA ⟨x, hx⟩ low => ?_⟩
    by_contra hcon
    push Not at hcon
    have z := hcon x hx
    have x0 : 0 < x := hA hx
    have l := low x hx (x / 2) (by linarith) (by linarith)
    rw [dt] at z l
    have hq : δ (some 0) ≤ 0 := by have : _ ≤ (0 : ℝ) := hray 1 zero_le_one; simpa using this
    have q0 : δ (some 0) = 0 := by
      by_contra hne
      have : δ (some 0) < 0 := lt_of_le_of_ne hq hne
      nlinarith
    refine hδ (funext fun o => ?_)
    match o with
    | none => rw [q0] at z; simpa using z
    | some 0 => exact q0
  · have ht : t (some 0) ≤ 0 := ht
    match o with
    | none => exact ⟨1, one_pos, fun ε _ _ => (by rw [step_coord_one]; simpa using ht : (_ : ℝ) ≤ 0), fun x => free_step (exp_edge_int ht) σ x⟩
    | some 0 => exact absurd rfl ho
  · refine ⟨1, one_pos, fun ε e1 _ => (by rw [step_coord_one, h0']; simp only [ite_true]; linarith : (_ : ℝ) ≤ 0), fun x => exp_step ?_ ht (B := x) fun u hu hux => ⟨by positivity, ?_⟩⟩
    · have c : ContinuousOn (fun u => (-1 : ℝ) * (hazOf expFam exp_X).T u (some 0)) (Ioi 0) := continuousOn_const.mul (continuousOn_pi.mp (hazOf expFam exp_X).cont_T (some 0))
      exact c.abs.mul (continuousOn_const.sup (continuousOn_const.mul c).rexp)
    · have e : (hazOf expFam exp_X).T u (some 0) = u := rfl
      rw [e, max_eq_left (exp_le_one_iff.mpr (by linarith)), mul_one, neg_one_mul, abs_neg, abs_of_pos hu]; exact hux

/-- The rows with the ages in the unit `x^b`. -/
noncomputable def powRows (b : ℝ) (rows : List PRow) : List PRow := rows.map fun r => ⟨r.x ^ b, 0, r.n, r.failed⟩

lemma powRows_new (h : FromNew rows) (b : ℝ) : FromNew (powRows b rows) := by
  constructor
  · intro r hr
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hr
    have := h.1 s hs
    exact ⟨le_rfl, rpow_pos_of_pos (this.1.trans_lt this.2.1) _, this.2.2⟩
  · intro r hr
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hr; rfl

/-- `R log b + (b - 1) Σ d y`. -/
noncomputable def shapePart (rows : List PRow) (b : ℝ) : ℝ := (rows.map fun r => if r.failed then r.n * (log b + (b - 1) * log r.x) else 0).sum

/-- `(κ, -q)`. -/
def pair (κ q : ℝ) : Option (Fin 1) → ℝ
  | none => κ
  | some _ => -q

lemma pair_of (t : Option (Fin 1) → ℝ) : t = pair (t none) (-t (some 0)) := by
  funext o; match o with
  | none => rfl
  | some 0 => exact (neg_neg _).symm

lemma WLik_eq (h : FromNew rows) (b κ : ℝ) {q : ℝ} (hq : 0 ≤ q) : WLik rows b κ q = shapePart rows b + PromotionHazard.logLik (hazOf expFam exp_X) (seenOf (powRows b rows)) (pair κ q) := by
  have N := powRows_new h b
  have hK : pair κ q (some 0) ≤ 0 := neg_nonpos.mpr hq
  have hv : ∀ u, 0 < u → (hazOf expFam exp_X).v (pair κ q) u = κ - q * u := fun u hu => by rw [exp_haz _ hu]; simp only [pair]; ring
  have int := (seen_integral N.1 (f := fun u => exp ((hazOf expFam exp_X).v (pair κ q) u)) fun r hr => by rw [N.2 r hr]; exact exp_edge_int hK r.x).2
  unfold PromotionHazard.logLik load
  rw [int]
  unfold WLik shapePart gain seenOf powRows; simp only
  clear int N
  induction rows with
  | nil => simp
  | cons r rows ih =>
    have ih := ih ⟨fun s hs => h.1 s (List.mem_cons_of_mem _ hs), fun s hs => h.2 s (List.mem_cons_of_mem _ hs)⟩
    have lr := h.1 r List.mem_cons_self
    have w0 : 0 < r.x ^ b := rpow_pos_of_pos (lr.1.trans_lt lr.2.1) _
    have cut : ∫ u in Ioc 0 (r.x ^ b), exp ((hazOf expFam exp_X).v (pair κ q) u) = exp κ * expInt q (r.x ^ b) := by
      unfold expInt; rw [← integral_const_mul]
      refine setIntegral_congr_fun measurableSet_Ioc fun u hu => ?_
      rw [hv u hu.1, sub_eq_add_neg, exp_add]
    simp only [List.map_cons, List.sum_cons]
    rw [ih, cut]
    by_cases hf : r.failed = true
    · simp only [List.filter_cons, hf, ite_true, List.map_cons, List.sum_cons]; rw [hv _ w0]; ring
    · simp only [Bool.not_eq_true] at hf
      simp only [List.filter_cons, hf, Bool.false_eq_true, ite_false]; ring

/-- `R`, `Σ n w`, `Σ n w²`, `Σ d w`. -/
noncomputable def failWeight (rows : List PRow) : ℝ := (rows.map fun r => if r.failed then r.n else 0).sum
noncomputable def sumW (rows : List PRow) (b : ℝ) : ℝ := (rows.map fun r => r.n * r.x ^ b).sum
noncomputable def sumWW (rows : List PRow) (b : ℝ) : ℝ := (rows.map fun r => r.n * (r.x ^ b) ^ 2).sum
noncomputable def sumDW (rows : List PRow) (b : ℝ) : ℝ := (rows.map fun r => if r.failed then r.n * r.x ^ b else 0).sum

/-- The page's `c(b) = R / Σ n w`, and `s(b) = c(b) Σ n w² / 2 - Σ d w`. -/
noncomputable def cAt (rows : List PRow) (b : ℝ) : ℝ := failWeight rows / sumW rows b
noncomputable def sAt (rows : List PRow) (b : ℝ) : ℝ := 1 / 2 * cAt rows b * sumWW rows b - sumDW rows b

lemma sumW_pos (h : FromNew rows) (hne : rows ≠ []) (b : ℝ) : 0 < sumW rows b := by
  refine List.sum_pos _ (fun y hy => ?_) (by simpa using hne)
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hy
  have := h.1 r hr
  exact mul_pos this.2.2 (rpow_pos_of_pos (this.1.trans_lt this.2.1) _)

lemma failWeight_pos (h : FromNew rows) (hf : ∃ r ∈ rows, r.failed = true) : 0 < failWeight rows := by
  obtain ⟨r, hr, hf⟩ := hf
  have nn : ∀ y ∈ rows.map fun r => if r.failed then r.n else 0, 0 ≤ y := fun y hy => by
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hy
    split_ifs <;> [exact (h.1 s hs).2.2.le; exact le_rfl]
  have := List.single_le_sum nn _ (List.mem_map_of_mem (f := fun r : PRow => if r.failed then r.n else 0) hr)
  simp only [hf, ite_true] at this
  exact (h.1 r hr).2.2.trans_le this

/-- At `q = 0`. -/
lemma WLik_zero (h : FromNew rows) (b κ : ℝ) : WLik rows b κ 0 = shapePart rows b + failWeight rows * κ - exp κ * sumW rows b := by
  unfold WLik shapePart failWeight sumW
  induction rows with
  | nil => simp
  | cons r rows ih =>
    have ih := ih ⟨fun s hs => h.1 s (List.mem_cons_of_mem _ hs), fun s hs => h.2 s (List.mem_cons_of_mem _ hs)⟩
    have lr := h.1 r List.mem_cons_self
    have w0 : 0 < r.x ^ b := rpow_pos_of_pos (lr.1.trans_lt lr.2.1) _
    have e : expInt 0 (r.x ^ b) = r.x ^ b := by unfold expInt; simp [w0.le]
    simp only [List.map_cons, List.sum_cons]
    rw [ih, e]
    split_ifs <;> ring

lemma WLik_zero_top (h : FromNew rows) (hf : ∃ r ∈ rows, r.failed = true) (b κ : ℝ) : WLik rows b κ 0 ≤ WLik rows b (log (cAt rows b)) 0 := by
  have hne : rows ≠ [] := by rintro rfl; obtain ⟨r, hr, -⟩ := hf; simp at hr
  have R := failWeight_pos h hf
  have W := sumW_pos h hne b
  have c0 : 0 < cAt rows b := div_pos R W
  rw [WLik_zero h, WLik_zero h, exp_log c0]
  have h1 : cAt rows b * sumW rows b = failWeight rows := div_mul_cancel₀ _ W.ne'
  -- the tangent of the exponential
  have := add_one_le_exp (κ - log (cAt rows b))
  rw [exp_sub, exp_log c0, le_div_iff₀ c0] at this
  have := mul_le_mul_of_nonneg_right this W.le
  rw [mul_assoc, h1] at this
  rw [h1]
  linarith

lemma sum_map_mul (l : List PRow) (f : PRow → ℝ) (c : ℝ) : (l.map fun r => c * f r).sum = c * (l.map f).sum := List.sum_map_mul_left _ _ _

/-- **Theorem 23 (a)** of counts.rst. At each shape `b` the function `L` has one highest point among all `(κ, q)` with `q ≥ 0`, and it is a member, `q > 0`, exactly if `s(b) > 0`; then the best member at that shape is that point. If `s(b) ≤ 0` it is `(log c(b), 0)`, and no member is best at that shape. -/
theorem promotion_weibull_shape (h : FromNew rows) (hf : ∃ r ∈ rows, r.failed = true) (b : ℝ) :
    ∃ κ q, 0 ≤ q ∧ (∀ κ' q', 0 ≤ q' → (κ', q') ≠ (κ, q) → WLik rows b κ' q' < WLik rows b κ q) ∧ (0 < q ↔ 0 < sAt rows b) ∧
      ((∃ κ' q', 0 < q' ∧ ∀ κ'' q'', 0 < q'' → WLik rows b κ'' q'' ≤ WLik rows b κ' q') ↔ 0 < sAt rows b) ∧ (sAt rows b ≤ 0 → κ = log (cAt rows b) ∧ q = 0) := by
  have N := powRows_new h b
  obtain ⟨r0, hr0, hf0⟩ := hf
  have hne : rows ≠ [] := by rintro rfl; simp at hr0
  have hf' : ∃ r ∈ powRows b rows, r.failed = true := ⟨_, List.mem_map_of_mem (f := fun r : PRow => (⟨r.x ^ b, 0, r.n, r.failed⟩ : PRow)) hr0, hf0⟩
  obtain ⟨X, W⟩ := setting exp_edge N (by obtain ⟨r, hr, hf⟩ := hf'; exact ⟨r.x, r, hr, hf, rfl⟩) hf'
  obtain ⟨t, htK, ht0, ft, uniq, iff, low⟩ := edge_or_member W
  have R := failWeight_pos h ⟨r0, hr0, hf0⟩
  have S := sumW_pos h hne b
  have c0 : 0 < cAt rows b := div_pos R S
  have fin : ∀ y ∈ expK, Finite' (hazOf expFam exp_X) (seenOf (powRows b rows)) y := fun y hy => (seen_integral N.1 fun r hr => by rw [N.2 r hr]; exact exp_edge_int hy r.x).1
  have mem : ∀ κ q, 0 ≤ q → pair κ q ∈ expK := fun κ q hq => (neg_nonpos.mpr hq : -q ≤ 0)
  -- the point of the edge
  have tc : t = pair (log (cAt rows b)) 0 := by
    by_contra hn
    have := uniq (pair (log (cAt rows b)) 0) (mem _ _ le_rfl) neg_zero (fin _ (mem _ _ le_rfl)) (Ne.symm hn)
    have e : t = pair (t none) 0 := by have := pair_of t; rwa [ht0, neg_zero] at this
    have h1 := WLik_zero_top h ⟨r0, hr0, hf0⟩ b (t none)
    rw [WLik_eq h b _ le_rfl, WLik_eq h b _ le_rfl, ← e] at h1
    linarith
  -- the slope there
  have inw : inward (hazOf expFam exp_X) (seenOf (powRows b rows)) t (some 0) = sAt rows b := by
    rw [turn_eq exp_edge N htK ht0 trivial, tc]
    unfold turn sAt sumWW sumDW powRows
    simp only [List.map_map]
    have one : ∀ r ∈ rows, ((fun r : PRow => r.n * ∫ u in Ioc 0 r.x, expFam.T u 0 * exp ((hazOf expFam exp_X).v (pair (log (cAt rows b)) 0) u)) ∘ fun r : PRow => (⟨r.x ^ b, 0, r.n, r.failed⟩ : PRow)) r = 1 / 2 * cAt rows b * (r.n * (r.x ^ b) ^ 2) := fun r hr => by
      have lr := h.1 r hr
      have w0 : 0 < r.x ^ b := rpow_pos_of_pos (lr.1.trans_lt lr.2.1) _
      simp only [Function.comp]
      have e : ∫ u in Ioc 0 (r.x ^ b), expFam.T u 0 * exp ((hazOf expFam exp_X).v (pair (log (cAt rows b)) 0) u) = ∫ u in Ioc 0 (r.x ^ b), cAt rows b * u := by
        refine setIntegral_congr_fun measurableSet_Ioc fun u hu => ?_
        rw [exp_haz _ hu.1]; simp only [pair]; rw [neg_zero, zero_mul, add_zero, exp_log c0]; exact mul_comm _ _
      rw [e, integral_const_mul, ← intervalIntegral.integral_of_le w0.le, integral_id]; ring
    rw [List.map_congr_left one, sum_map_mul]
    rfl
  rw [inw] at iff low
  have val : ∀ κ q, 0 ≤ q → ∀ κ' q', 0 ≤ q' → (WLik rows b κ q < WLik rows b κ' q' ↔ PromotionHazard.logLik (hazOf expFam exp_X) (seenOf (powRows b rows)) (pair κ q) < PromotionHazard.logLik (hazOf expFam exp_X) (seenOf (powRows b rows)) (pair κ' q')) := fun κ q hq κ' q' hq' => by
    rw [WLik_eq h b κ hq, WLik_eq h b κ' hq']; exact add_lt_add_iff_left _
  have member : ∀ κ q, 0 < q → pair κ q ∈ natural expFam := fun κ q hq => (neg_lt_zero.mpr hq : -q < 0)
  have iff' : (∃ κ' q', 0 < q' ∧ ∀ κ'' q'', 0 < q'' → WLik rows b κ'' q'' ≤ WLik rows b κ' q') ↔ 0 < sAt rows b := by
    rw [← iff]
    constructor
    · rintro ⟨κ', q', hq', hb⟩
      refine ⟨_, member κ' q' hq', fun y hy => ?_⟩
      have hy0 : 0 < -y (some 0) := neg_pos.mpr hy
      have := not_lt.mpr (hb (y none) _ hy0)
      rw [val _ _ hq'.le _ _ hy0.le, ← pair_of, not_lt] at this; exact this
    · rintro ⟨x, hx, hb⟩
      have hx0 : 0 < -x (some 0) := neg_pos.mpr hx
      refine ⟨x none, _, hx0, fun κ'' q'' hq'' => ?_⟩
      have := not_lt.mpr (hb _ (member κ'' q'' hq''))
      rw [← not_lt, val _ _ hx0.le _ _ hq''.le, ← pair_of]; exact this
  rcases le_or_gt (sAt rows b) 0 with hs | hs
  · refine ⟨log (cAt rows b), 0, le_rfl, fun κ' q' hq' hne' => ?_, ⟨fun h => absurd h (lt_irrefl _), fun h => absurd h (not_lt.mpr hs)⟩, iff', fun _ => ⟨rfl, rfl⟩⟩
    rw [val _ _ hq' _ _ le_rfl, ← tc]
    rcases hq'.eq_or_lt with rfl | hq'
    · refine uniq _ (mem _ _ le_rfl) neg_zero (fin _ (mem _ _ le_rfl)) fun e => hne' ?_
      rw [tc] at e
      exact Prod.ext (congrFun e none) rfl
    · exact (low hs).1 _ (member κ' q' hq')
  · obtain ⟨x, hx, hb⟩ := iff.mpr hs
    have hx0 : 0 < -x (some 0) := neg_pos.mpr hx
    refine ⟨x none, -x (some 0), hx0.le, fun κ' q' hq' hne' => ?_, ⟨fun _ => hs, fun _ => hx0⟩, iff', fun h => absurd h (not_le.mpr hs)⟩
    rw [val _ _ hq' _ _ hx0.le, ← pair_of]
    have nx : pair κ' q' ≠ x := fun e => hne' (by rw [← e]; exact Prod.ext rfl (by simp only [pair]; exact (neg_neg _).symm))
    rcases hq'.eq_or_lt with rfl | hq'
    · -- a member next to the edge is above it
      obtain ⟨ε₀, e1, e2, e3⟩ := W.into t htK ht0 ft
      obtain ⟨ε, ⟨-, hlt⟩, e4, e5⟩ := ((lik_gain W.good ft e1 e3 (by have := inw; unfold inward at this; rw [this]; exact hs)).and (by filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Iic_mem_nhds e1)] with ε h1 h2 using (⟨h1, h2⟩ : 0 < ε ∧ ε ≤ ε₀))).exists
      have m1 : t + ε • -unit (some 0) ∈ natural expFam := by
        change t (some 0) + ε * -(unit (some 0) : Option (Fin 1) → ℝ) (some 0) < 0
        rw [ht0, unit_same]; linarith
      have h1 := hb _ m1
      have h2 : PromotionHazard.logLik (hazOf expFam exp_X) (seenOf (powRows b rows)) (pair κ' 0) ≤ PromotionHazard.logLik (hazOf expFam exp_X) (seenOf (powRows b rows)) t := by
        by_cases e : pair κ' 0 = t
        · rw [e]
        · exact (uniq _ (mem _ _ le_rfl) neg_zero (fin _ (mem _ _ le_rfl)) e).le
      linarith
    · -- strictly concave
      have my := member κ' q' hq'
      have hc := promotion_concave (F := expFam) (hX := exp_X) N.1 (by intro e; obtain ⟨r, hr, -⟩ := hf'; rw [e] at hr; simp at hr)
      have hm := hc.2 my hx nx (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
      have := hb _ (hc.1 my hx (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num))
      simp only [smul_eq_mul] at hm
      linarith

end Surpyval.PromotionWeibull

#print axioms Surpyval.PromotionWeibull.promotion_weibull_shape
