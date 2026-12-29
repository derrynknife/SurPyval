import SurpyvalProofs.FrailtyPrekopa
import SurpyvalProofs.GammaDirectScale
import SurpyvalProofs.GammaDirectDigamma
import SurpyvalProofs.GeneralBest

/-!
# The Gamma in the shape and `u = k log(r / k)`

`docs/proofs/gamma_beta_gompertz.rst`, Lemma 6: in `(k, u)` the log-likelihood of a Gamma, on any rows of which none was seen late, is a concave function plus a function of `k` alone. It holds with covariates on the log of the life too, so a row comes with a linear function `X` of the
coefficients: `log(rᵢ / k) = Xᵢ c`, and `u = k c`. Without covariates `u` is a number and `X` does nothing.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzSplit

open GammaDirectLaw GammaDirectScale GammaDirectDigamma FrailtyPrekopa

/-- **Lemma 1** of gamma_beta_gompertz.rst as it is used on the page: the log of the integral of `e^p` over an interval is concave in what the interval and `p` depend on, if `p` is concave in that and the number `w` together, and the ends move so that a mean of two intervals is in the interval at the mean. -/
theorem log_mass_concave {P : Type*} [AddCommGroup P] [Module ℝ P] {C : Set P} (hC : Convex ℝ C) {Z : P → Set ℝ} {p : P → ℝ → ℝ} (oZ : ∀ x ∈ C, IsOpen (Z x)) (cZ : ∀ x ∈ C, (Z x).OrdConnected) (nZ : ∀ x ∈ C, (Z x).Nonempty) (cp : ∀ x ∈ C, Continuous (p x))
    (ip : ∀ x ∈ C, IntegrableOn (fun w => exp (p x w)) (Z x))
    (H : ∀ x ∈ C, ∀ y ∈ C, ∀ a b : ℝ, 0 < a → 0 < b → a + b = 1 → ∀ s ∈ Z x, ∀ t ∈ Z y, a * s + b * t ∈ Z (a • x + b • y) ∧ a * p x s + b * p y t ≤ p (a • x + b • y) (a * s + b * t)) :
    ConcaveOn ℝ C fun x => log (∫ w in Z x, exp (p x w)) := by
  refine ⟨hC, fun x hx y hy a b ha hb hab => ?_⟩
  rcases eq_or_lt_of_le ha with rfl | ha
  · obtain rfl : b = 1 := by linarith
    simp
  rcases eq_or_lt_of_le hb with rfl | hb
  · obtain rfl : a = 1 := by linarith
    simp
  have hm := hC hx hy ha.le hb.le hab
  have pos : ∀ z ∈ C, 0 < ∫ w in Z z, exp (p z w) := fun z hz => by
    rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun t => (exp_pos _).le) (ip z hz)]
    have : Function.support (fun w => exp (p z w)) ∩ Z z = Z z := inter_eq_right.2 fun t _ => (exp_pos _).ne'
    rw [this]; exact (oZ z hz).measure_pos _ (nZ z hz)
  have key := (prekopa_leindler (f := fun w => exp (p x w)) (g := fun w => exp (p y w)) (h := (Z (a • x + b • y)).indicator fun w => exp (p (a • x + b • y) w)) (cZ x hx) (oZ x hx) (nZ x hx) (ip x hx) (cp x hx).rexp.continuousOn (fun _ _ => exp_pos _) (cZ y hy) (oZ y hy) (nZ y hy) (ip y hy)
    (cp y hy).rexp.continuousOn (fun _ _ => exp_pos _) ((ip _ hm).integrable_indicator (oZ _ hm).measurableSet) (fun w => indicator_nonneg (fun _ _ => (exp_pos _).le) w) ha hb hab fun s hs t ht => by
      obtain ⟨h1, h2⟩ := H x hx y hy a b ha hb hab s hs t ht
      rw [indicator_of_mem h1, ← exp_mul, ← exp_mul, ← exp_add]
      exact exp_le_exp.2 (by linarith)).1
  rw [integral_indicator (oZ _ hm).measurableSet] at key
  have h1 := pos x hx
  have h2 := pos y hy
  have := log_le_log (by positivity) key
  rw [log_mul (rpow_pos_of_pos h1 a).ne' (rpow_pos_of_pos h2 b).ne', log_rpow h1, log_rpow h2] at this
  simpa only [smul_eq_mul] using this

/-! ## `k e^{w / k}` -/

/-- `k e^{w / k}` is convex in `(k, w)` together, and strictly where `w / k` differs. -/
lemma persp_convex {k k' : ℝ} (hk : 0 < k) (hk' : 0 < k') (w w' : ℝ) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    (a * k + b * k') * exp ((a * w + b * w') / (a * k + b * k')) ≤ a * (k * exp (w / k)) + b * (k' * exp (w' / k')) ∧
      (w / k ≠ w' / k' → (a * k + b * k') * exp ((a * w + b * w') / (a * k + b * k')) < a * (k * exp (w / k)) + b * (k' * exp (w' / k'))) := by
  have hm : 0 < a * k + b * k' := by positivity
  have h1 : 0 < a * k / (a * k + b * k') := by positivity
  have h2 : 0 < b * k' / (a * k + b * k') := by positivity
  have h3 : a * k / (a * k + b * k') + b * k' / (a * k + b * k') = 1 := by field_simp
  have e : (a * w + b * w') / (a * k + b * k') = a * k / (a * k + b * k') * (w / k) + b * k' / (a * k + b * k') * (w' / k') := by field_simp
  have e2 : a * (k * exp (w / k)) + b * (k' * exp (w' / k')) = (a * k + b * k') * (a * k / (a * k + b * k') * exp (w / k) + b * k' / (a * k + b * k') * exp (w' / k')) := by field_simp
  rw [e, e2]
  constructor
  · have := convexOn_exp.2 (mem_univ (w / k)) (mem_univ (w' / k')) h1.le h2.le h3
    simp only [smul_eq_mul] at this
    exact mul_le_mul_of_nonneg_left this hm.le
  · intro hne
    have := strictConvexOn_exp.2 (mem_univ (w / k)) (mem_univ (w' / k')) hne h1 h2 h3
    simp only [smul_eq_mul] at this
    exact mul_lt_mul_of_pos_left this hm

/-- The exponent of the page, `w - k e^{w / k}`. -/
noncomputable def expo (k w : ℝ) : ℝ := w - k * exp (w / k)

lemma expo_core {k : ℝ} (hk : 0 < k) (w : ℝ) : exp (expo k w) = exp (-k) * core k (w / k) := by
  unfold expo core phi; rw [← exp_add]; congr 1; field_simp; ring

lemma continuous_expo (k : ℝ) : Continuous (expo k) := by unfold expo; fun_prop

lemma integrable_expo {k : ℝ} (hk : 0 < k) : Integrable fun w => exp (expo k w) := by
  simp only [expo_core hk]
  exact ((integrable_core hk).comp_div hk.ne').const_mul _

/-- The integral in `w` and that in the log of the life. -/
lemma mass_scaled {k : ℝ} (hk : 0 < k) {A : Set ℝ} (hA : MeasurableSet A) : ∫ w in A, exp (expo k w) = k * exp (-k) * ∫ w in {w | k * w ∈ A}, core k w := by
  have hB : MeasurableSet {w | k * w ∈ A} := (measurable_const_mul k) hA
  have h := Measure.integral_comp_div (fun w => {w | k * w ∈ A}.indicator (core k) w) k
  rw [integral_indicator hB, abs_of_pos hk, smul_eq_mul] at h
  rw [mul_right_comm, ← h, ← integral_mul_const, ← integral_indicator hA]
  refine integral_congr_ae (Eventually.of_forall fun w => ?_)
  have e : k * (w / k) = w := by field_simp
  by_cases hw : w ∈ A
  · have : w / k ∈ {w | k * w ∈ A} := by simpa only [mem_ofPred_eq, e] using hw
    simp only [indicator_of_mem hw, indicator_of_mem this, expo_core hk]; ring
  · have : w / k ∉ {w | k * w ∈ A} := by simpa only [mem_ofPred_eq, e] using hw
    simp only [indicator_of_notMem hw, indicator_of_notMem this, zero_mul]

/-! ## The rows -/

/-- The range of `w = k log x + v` that a row allows. An age of 0 is no end. -/
noncomputable def zone (row : Row) (k v : ℝ) : Set ℝ :=
  match row.seen with
  | .failedAt _ => univ
  | .running x => Ioi (k * log x + v)
  | .failedBy x => Iio (k * log x + v)
  | .failedBetween a b => {w | (0 < a → k * log a + v < w) ∧ w < k * log b + v}

/-- What is left of a row when `K` is taken off. -/
noncomputable def rest (row : Row) (k v : ℝ) : ℝ :=
  match row.seen with
  | .failedAt x => expo k (k * log x + v) - log x
  | _ => log (∫ w in zone row k v, exp (expo k w))

/-- 1 for a row that is a range (still running, found failed, failed between two looks), 0 for an exact failure. -/
noncomputable def range (row : Row) : ℝ := match row.seen with
  | .failedAt _ => 0
  | _ => 1

lemma zone_open (row : Row) (k v : ℝ) : IsOpen (zone row k v) := by
  unfold zone; split
  · exact isOpen_univ
  · exact isOpen_Ioi
  · exact isOpen_Iio
  · next a b _ =>
    by_cases h : 0 < a
    · simp only [h, forall_const]; exact isOpen_Ioo
    · simp only [h, false_imp_iff, true_and]; exact isOpen_Iio

lemma zone_interval (row : Row) (k v : ℝ) : (zone row k v).OrdConnected := by
  unfold zone; split
  · exact ordConnected_univ
  · exact ordConnected_Ioi
  · exact ordConnected_Iio
  · next a b _ =>
    by_cases h : 0 < a
    · simp only [h, forall_const]; exact ordConnected_Ioo
    · simp only [h, false_imp_iff, true_and]; exact ordConnected_Iio

lemma zone_nonempty {row : Row} (h : row.Plain) {k : ℝ} (hk : 0 < k) (v : ℝ) : (zone row k v).Nonempty := by
  obtain ⟨⟨-, -, hl⟩, -, -⟩ := h
  unfold zone; split
  · exact univ_nonempty
  · exact nonempty_Ioi
  · exact nonempty_Iio
  · next a b hs =>
    rw [hs] at hl
    by_cases ha : 0 < a
    · simp only [ha, forall_const]
      exact nonempty_Ioo.2 (by have := mul_lt_mul_of_pos_left (log_lt_log ha hl.2.1) hk; linarith)
    · simp only [ha, false_imp_iff, true_and]; exact nonempty_Iio

lemma zone_mean (row : Row) {k k' v v' a b s t : ℝ} (ha : 0 < a) (hb : 0 < b) (hs : s ∈ zone row k v) (ht : t ∈ zone row k' v') : a * s + b * t ∈ zone row (a * k + b * k') (a * v + b * v') := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => trivial
  | running x =>
    have h1 := mul_lt_mul_of_pos_left (show k * log x + v < s from hs) ha
    have h2 := mul_lt_mul_of_pos_left (show k' * log x + v' < t from ht) hb
    change (a * k + b * k') * log x + (a * v + b * v') < a * s + b * t; linarith
  | failedBy x =>
    have h1 := mul_lt_mul_of_pos_left (show s < k * log x + v from hs) ha
    have h2 := mul_lt_mul_of_pos_left (show t < k' * log x + v' from ht) hb
    change a * s + b * t < (a * k + b * k') * log x + (a * v + b * v'); linarith
  | failedBetween c d =>
    refine ⟨fun hc => ?_, ?_⟩
    · have h1 := mul_lt_mul_of_pos_left (hs.1 hc) ha
      have h2 := mul_lt_mul_of_pos_left (ht.1 hc) hb
      linarith
    · have h1 := mul_lt_mul_of_pos_left hs.2 ha
      have h2 := mul_lt_mul_of_pos_left ht.2 hb
      linarith

/-- What is left of a row is concave in `(k, v)`. -/
theorem rest_concave {row : Row} (h : row.Plain) : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.1} fun p => rest row p.1 p.2 := by
  have hC : Convex ℝ {p : ℝ × ℝ | 0 < p.1} := (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.fst ℝ ℝ ℝ)
  have mass : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.1} fun p => log (∫ w in zone row p.1 p.2, exp (expo p.1 w)) := by
    refine log_mass_concave hC (Z := fun p => zone row p.1 p.2) (p := fun p => expo p.1) (fun p _ => zone_open _ _ _) (fun p _ => zone_interval _ _ _) (fun p hp => zone_nonempty h hp _) (fun p _ => continuous_expo _) (fun p hp => (integrable_expo hp).integrableOn) ?_
    intro p hp q hq a b ha hb _ s hs t ht
    refine ⟨by simpa using zone_mean row ha hb hs ht, ?_⟩
    have := (persp_convex hp hq s t ha hb).1
    simp only [expo, Prod.fst_add, Prod.smul_fst, smul_eq_mul]; linarith
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x =>
    refine ⟨hC, fun p hp q hq a b ha hb hab => ?_⟩
    rcases eq_or_lt_of_le ha with rfl | ha
    · obtain rfl : b = 1 := by linarith
      simp
    rcases eq_or_lt_of_le hb with rfl | hb
    · obtain rfl : a = 1 := by linarith
      simp
    have := (persp_convex hp hq (p.1 * log x + p.2) (q.1 * log x + q.2) ha hb).1
    have e : a * (p.1 * log x + p.2) + b * (q.1 * log x + q.2) = (a * p.1 + b * q.1) * log x + (a * p.2 + b * q.2) := by ring
    rw [e] at this
    simp only [rest, expo, Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, smul_eq_mul]
    have e3 : a * log x + b * log x = log x := by rw [← add_mul, hab, one_mul]
    linarith
  | _ => exact mass

/-- Lemma 6 for one row of the rate `k e^{v / k}`. -/
theorem row_split {row : Row} (h : row.Plain) {k : ℝ} (hk : 0 < k) (v : ℝ) :
    log (lawSeen (gammaDens k (k * exp (v / k))) (gammaSurv k (k * exp (v / k))) row) = rest row k v + (k * log k - log (Gamma k)) - range row * log k := by
  have hr : 0 < k * exp (v / k) := by positivity
  have hN := bigN_pos hk
  have at_age : ∀ {x : ℝ}, 0 < x → gammaSurv k (k * exp (v / k)) x = (∫ w in Ioi (log x + v / k), core k w) / bigN k := fun {x} hx => by
    have e : x * (k * exp (v / k)) / k = x * exp (v / k) := by field_simp
    rw [gammaSurv_scaled hk hr hx, e, log_mul hx.ne' (exp_pos _).ne', log_exp]
  have i := integrable_core hk
  have low : ∀ q, 1 - (∫ w in Ioi q, core k w) / bigN k = (∫ w in Iio q, core k w) / bigN k := fun q => by
    have h1 := integral_add_compl (s := Iic q) measurableSet_Iic i
    rw [compl_Iic, integral_core hk, integral_Iic_eq_integral_Iio] at h1
    field_simp; linarith
  have by_age : ∀ {x : ℝ}, 0 < x → gammaSurv k (k * exp (v / k)) 0 - gammaSurv k (k * exp (v / k)) x = (∫ w in Iio (log x + v / k), core k w) / bigN k := fun {x} hx => by
    rw [gammaSurv_zero hk hr, at_age hx, low]
  have key : ∀ {A : Set ℝ}, IsOpen A → A.Nonempty → log ((∫ w in {w | k * w ∈ A}, core k w) / bigN k) = log (∫ w in A, exp (expo k w)) + (k * log k - log (Gamma k)) - 1 * log k := fun {A} oA nA => by
    have pos : 0 < ∫ w in A, exp (expo k w) := by
      rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun t => (exp_pos _).le) (integrable_expo hk).integrableOn]
      have : Function.support (fun w => exp (expo k w)) ∩ A = A := inter_eq_right.2 fun t _ => (exp_pos _).ne'
      rw [this]; exact oA.measure_pos _ nA
    have e := mass_scaled hk oA.measurableSet
    have pos' : 0 < ∫ w in {w | k * w ∈ A}, core k w := by
      rw [e] at pos; exact (mul_pos_iff_of_pos_left (by positivity)).1 pos
    rw [e, log_div pos'.ne' hN.ne', log_bigN hk, log_mul (by positivity) pos'.ne', log_mul hk.ne' (exp_pos _).ne', log_exp]; ring
  have no := zone_open row k v
  have ne := zone_nonempty h hk v
  have sc : ∀ x, ∀ w, k * w < k * log x + v ↔ w < log x + v / k := fun x w => by
    rw [show k * log x + v = k * (log x + v / k) by field_simp]; exact mul_lt_mul_iff_right₀ hk
  have sc' : ∀ x, ∀ w, k * log x + v < k * w ↔ log x + v / k < w := fun x w => by
    rw [show k * log x + v = k * (log x + v / k) by field_simp]; exact mul_lt_mul_iff_right₀ hk
  obtain ⟨⟨-, -, hl⟩, ⟨l0, rtop⟩, hsay⟩ := id h
  obtain ⟨seen, l, r, n⟩ := row
  simp only at l0 rtop hl hsay
  subst l0 rtop
  cases seen with
  | failedAt x =>
    have hx : 0 < x := hl.1
    simp only [lawSeen, rest, range, zero_mul, sub_zero]
    rw [gamma_failed hk hr hx, log_mul hk.ne' (exp_pos _).ne', log_exp]
    unfold expo
    have e : exp ((k * log x + v) / k) = x * exp (v / k) := by rw [add_div, mul_div_cancel_left₀ _ hk.ne', exp_add, exp_log hx]
    rw [e]; field_simp; ring
  | running x =>
    have hx : 0 < x := hsay x rfl
    have h1 := key no ne
    have e : {w | k * w ∈ zone ⟨.running x, 0, ⊤, n⟩ k v} = Ioi (log x + v / k) := by ext w; exact sc' x w
    rw [e, ← at_age hx] at h1
    exact h1
  | failedBy x =>
    have hx : 0 < x := hl.1
    have h1 := key no ne
    have e : {w | k * w ∈ zone ⟨.failedBy x, 0, ⊤, n⟩ k v} = Iio (log x + v / k) := by ext w; exact sc x w
    rw [e, ← by_age hx] at h1
    exact h1
  | failedBetween c d =>
    have h1 := key no ne
    rcases eq_or_lt_of_le hl.1 with hc | hc
    · have e : {w | k * w ∈ zone ⟨.failedBetween c d, 0, ⊤, n⟩ k v} = Iio (log d + v / k) := by
        ext w; change ((0 < c → _) ∧ _) ↔ _
        simp only [← hc, lt_irrefl, false_imp_iff, true_and]; exact sc d w
      have hd : 0 < d := by rw [hc]; exact hl.2.1
      rw [e, ← by_age hd] at h1
      rw [← hc] at h1 ⊢
      exact h1
    · have hd : 0 < d := hc.trans hl.2.1
      have e : {w | k * w ∈ zone ⟨.failedBetween c d, 0, ⊤, n⟩ k v} = Ioo (log c + v / k) (log d + v / k) := by
        ext w; change ((0 < c → _) ∧ _) ↔ _
        simp only [hc, forall_const]; exact and_congr (sc' c w) (sc d w)
      have hq : log c + v / k ≤ log d + v / k := by have := log_le_log hc hl.2.1.le; linarith
      have e2 : (∫ w in Ioo (log c + v / k) (log d + v / k), core k w) / bigN k = gammaSurv k (k * exp (v / k)) c - gammaSurv k (k * exp (v / k)) d := by
        rw [at_age hc, at_age hd, ← sub_div, ← integral_Ioc_eq_integral_Ioo]
        congr 1
        rw [← Ioc_union_Ioi_eq_Ioi hq, setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi i.integrableOn i.integrableOn]; ring
      rw [e, e2] at h1
      exact h1

/-! ## The sample -/

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- The log-likelihood of a Gamma whose rate is `rᵢ = k e^{Xᵢ u / k}`: covariates on the log of the life, with the coefficients `c = u / k`. -/
noncomputable def covLogLik (rows : List (Row × (E →ₗ[ℝ] ℝ))) (k : ℝ) (u : E) : ℝ :=
  (rows.map fun d => gammaLogLik [d.1] k (k * exp (d.2 u / k))).sum

/-- Without covariates it is that of the rows at the rate `r = k e^{u / k}`, which is any rate. -/
lemma covLogLik_plain (rows : List Row) (k u : ℝ) : covLogLik (rows.map fun row => (row, (LinearMap.id : ℝ →ₗ[ℝ] ℝ))) k u = gammaLogLik rows k (k * exp (u / k)) := by
  unfold covLogLik gammaLogLik lawLogLik
  rw [List.map_map]; refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
  simp

lemma rate_onto {k r : ℝ} (hk : 0 < k) (hr : 0 < r) : k * exp (k * log (r / k) / k) = r := by
  rw [mul_div_cancel_left₀ _ hk.ne', exp_log (by positivity)]; field_simp

/-- The weight of all rows. -/
noncomputable def allWeight (rows : List (Row × (E →ₗ[ℝ] ℝ))) : ℝ := (rows.map fun d => d.1.n).sum

/-- The weight of the ranges. -/
noncomputable def rangeWeight (rows : List (Row × (E →ₗ[ℝ] ℝ))) : ℝ := (rows.map fun d => d.1.n * range d.1).sum

/-- The page's `K`, for the weights `n` of all rows and `m` of the ranges. -/
noncomputable def shapePart (n m k : ℝ) : ℝ := n * (k * log k - log (Gamma k)) - m * log k

/-- The page's `Q`. -/
noncomputable def restPart (rows : List (Row × (E →ₗ[ℝ] ℝ))) (p : ℝ × E) : ℝ := (rows.map fun d => d.1.n * rest d.1 p.1 (d.2 p.2)).sum

/-- `Q` is concave for `k > 0` and every `u`. -/
lemma restPart_concave {rows : List (Row × (E →ₗ[ℝ] ℝ))} (h : ∀ d ∈ rows, d.1.Plain) : ConcaveOn ℝ {p : ℝ × E | 0 < p.1} (restPart rows) := by
  have hC : Convex ℝ {p : ℝ × E | 0 < p.1} := (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.fst ℝ ℝ E)
  induction rows with
  | nil => exact concaveOn_const 0 hC
  | cons d rows ih =>
    have h1 := h d List.mem_cons_self
    have h2 : ConcaveOn ℝ {p : ℝ × E | 0 < p.1} fun p => rest d.1 p.1 (d.2 p.2) := (rest_concave h1).comp_linearMap (LinearMap.prodMap LinearMap.id d.2)
    have h3 := (h2.smul h1.1.1.le).add (ih fun d' hd' => h d' (List.mem_cons_of_mem _ hd'))
    refine h3.congr fun p _ => ?_
    simp [restPart]

/-- The slope of `K`. -/
lemma hasDerivAt_shapePart (n m : ℝ) {k : ℝ} (hk : 0 < k) : HasDerivAt (shapePart n m) (n * (log k + 1 - psi k) - m / k) k := by
  have h1 := ((((hasDerivAt_id k).mul (hasDerivAt_log hk.ne')).sub (hasDerivAt_logGamma hk)).const_mul n).sub ((hasDerivAt_log hk.ne').const_mul m)
  refine h1.congr_deriv ?_
  simp only [id]; field_simp

/-- And its second derivative. -/
lemma hasDerivAt_shapeSlope (n m : ℝ) {k : ℝ} (hk : 0 < k) : HasDerivAt (fun k => n * (log k + 1 - psi k) - m / k) ((m - n * spread k) / k ^ 2) k := by
  have d := (hasDerivAt_psi hk).differentiableAt.hasDerivAt
  have h1 := ((((hasDerivAt_log hk.ne').add_const 1).sub d).const_mul n).sub ((hasDerivAt_inv hk.ne').const_mul m)
  refine (h1.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall fun x => by simp [div_eq_mul_inv])
  unfold spread; field_simp; ring

/-- **Lemma 6** of gamma_beta_gompertz.rst, on any rows none of which was seen late, with covariates or without. With `n` the weight of all rows and `m` that of the ranges, the log-likelihood of a Gamma at the shape `k > 0` and the rates `k e^{Xᵢ u / k}` is `Q(k, u) + K(k)`, with `Q` concave on
all `(k, u)` with `k > 0`, and `K(k) = n (k log k - log Γ(k)) - m log k`, whose second derivative is `(m - n s(k)) / k²`, `s(k) = k² ψ'(k) - k`. -/
theorem gamma_split {rows : List (Row × (E →ₗ[ℝ] ℝ))} (h : ∀ d ∈ rows, d.1.Plain) :
    (∀ k u, 0 < k → covLogLik rows k u = restPart rows (k, u) + shapePart (allWeight rows) (rangeWeight rows) k) ∧ ConcaveOn ℝ {p : ℝ × E | 0 < p.1} (restPart rows) ∧
      (∀ n m k, 0 < k → HasDerivAt (shapePart n m) (n * (log k + 1 - psi k) - m / k) k ∧ HasDerivAt (fun k => n * (log k + 1 - psi k) - m / k) ((m - n * (k ^ 2 * deriv psi k - k)) / k ^ 2) k) := by
  refine ⟨fun k u hk => ?_, restPart_concave h, fun n m k hk => ⟨hasDerivAt_shapePart n m hk, hasDerivAt_shapeSlope n m hk⟩⟩
  induction rows with
  | nil => simp [covLogLik, restPart, shapePart, allWeight, rangeWeight]
  | cons d rows ih =>
    have h1 := h d List.mem_cons_self
    have h2 := ih fun d' hd' => h d' (List.mem_cons_of_mem _ hd')
    have h3 := gammaLogLik_whole (rows := [d.1]) (by simpa using h1.2.1) hk (by positivity : 0 < k * exp (d.2 u / k))
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, row_split h1 hk] at h3
    simp only [covLogLik, restPart, shapePart, allWeight, rangeWeight, List.map_cons, List.sum_cons] at h2 ⊢
    rw [h2, h3]; ring

end Surpyval.GammaBetaGompertzSplit

#print axioms Surpyval.GammaBetaGompertzSplit.log_mass_concave
#print axioms Surpyval.GammaBetaGompertzSplit.gamma_split
