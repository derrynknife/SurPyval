import SurpyvalProofs.TruncatedPlanes
import SurpyvalProofs.TruncatedTiltLimits

/-!
# The BirnbaumSaunders: steep members

For **Theorem 15** of `docs/proofs/truncated.rst`. The definitions are those of `TruncatedPlanes.lean`: on the log `y` of the age, `place θ y = u exp (y / 2) - v exp (-y / 2)` is a standard normal's.

* `saunders_member`: a member as `TruncatedMembers.lean` takes them; the swap of `u` and `v` is the mirror image (`saunders_lik_flip`);
* `saunders_steep`: members with `u + v` ever larger end no higher than `T`, where one time is touched from both sides, and else at minus infinity;
* `saunders_gatherer`: they gather at any time, which Theorems 3 and 4 ask for.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedSaunders

open TruncatedDefinitions TruncatedPlanes TruncatedMembers TruncatedTiltLaws TruncatedLimits TruncatedLimitsRight TruncatedLimitsCeiling TruncatedTouch TruncatedLimitsWhole TruncatedGoesOut

lemma inside_quadrant {θ : ℝ × ℝ} (h : θ ∈ Inside) : θ ∈ Quadrant := ⟨h.1.le, h.2.le, add_pos h.1 h.2⟩

/-- A BirnbaumSaunders as a member. -/
noncomputable def saunders_member {θ : ℝ × ℝ} (h : θ ∈ Quadrant) : Member where
  upTo := saundersUpTo θ
  dens y := normal.f (place θ y) * placeSlope θ y
  bot := rfl
  top := rfl
  mono p q hpq := by
    induction p with
    | bot =>
      induction q with
      | bot => exact absurd hpq (lt_irrefl _)
      | top => exact zero_lt_one
      | coe q => exact normal.F_pos _
    | top => exact absurd hpq not_top_lt
    | coe p =>
      induction q with
      | bot => exact absurd hpq not_lt_bot
      | top => exact normal.F_lt_one _
      | coe q => exact normal.mono (place_mono h (EReal.coe_lt_coe_iff.mp hpq))
  dens_pos y := mul_pos (normal.pos _) (placeSlope_pos h y)

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- What a row adds. -/
noncomputable def saundersAdd (θ : ℝ × ℝ) (row : LineRow) : ℝ := row.n * (log (saundersSeen θ row.seen) - log (saundersChance θ row.l row.r))

lemma saunders_member_add {θ : ℝ × ℝ} (h : θ ∈ Quadrant) (row : LineRow) : (saunders_member h).add row = saundersAdd θ row := by
  unfold Member.add saundersAdd
  cases row.seen <;> rfl

lemma saunders_member_lik {θ : ℝ × ℝ} (h : θ ∈ Quadrant) : (saunders_member h).lik D = saundersLik D θ := Finset.sum_congr rfl fun i _ => saunders_member_add h (D i)

lemma saunders_chance_pos {θ : ℝ × ℝ} (h : θ ∈ Quadrant) {p q : EReal} (hpq : p < q) : 0 < saundersChance θ p q := (saunders_member h).chance_pos hpq

/-- A range adds 0 at most. -/
lemma saunders_range_le {θ : ℝ × ℝ} (h : θ ∈ Quadrant) {row : LineRow} (hL : Fair row) (hr : ∀ y, row.seen ≠ .at y) : saundersAdd θ row ≤ 0 := by
  rw [← saunders_member_add h]
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact absurd rfl (hr y)
  | within p q => exact mul_nonpos_of_nonneg_of_nonpos hL.weight.le (sub_nonpos.mpr (log_le_log ((saunders_member h).chance_pos (hL.range p q rfl)) ((saunders_member h).chance_mono hL.first hL.last)))

/-! ## The mirror image -/

lemma normal_neg (z : ℝ) : normal.F (-z) = 1 - normal.F z ∧ normal.f (-z) = normal.f z := by
  constructor
  · change area (-z) / allArea = 1 - area z / allArea
    rw [area_neg, sub_div, div_self allArea_pos.ne']
  · change bell (-z) / allArea = bell z / allArea
    rw [bell_neg]

lemma place_swap (θ : ℝ × ℝ) (y : ℝ) : place θ.swap (-y) = -place θ y := by simp only [place, Prod.fst_swap, Prod.snd_swap]; ring_nf

lemma placeSlope_swap (θ : ℝ × ℝ) (y : ℝ) : placeSlope θ.swap (-y) = placeSlope θ y := by simp only [placeSlope, Prod.fst_swap, Prod.snd_swap]; ring_nf

lemma upTo_swap (θ : ℝ × ℝ) (e : EReal) : saundersUpTo θ.swap (-e) = 1 - saundersUpTo θ e := by
  induction e with
  | bot => simp
  | top => simp
  | coe y => rw [← EReal.coe_neg, saundersUpTo_coe, saundersUpTo_coe, place_swap, (normal_neg _).1]

lemma saunders_add_flip (θ : ℝ × ℝ) (row : LineRow) : saundersAdd θ.swap row.flip = saundersAdd θ row := by
  have c : ∀ p q : EReal, saundersChance θ.swap (-q) (-p) = saundersChance θ p q := fun p q => by unfold saundersChance; rw [upTo_swap, upTo_swap]; ring
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => simp only [saundersAdd, LineRow.flip, saundersSeen, place_swap, placeSlope_swap, (normal_neg _).2, c]
  | within p q => simp only [saundersAdd, LineRow.flip, saundersSeen, c]

lemma saunders_lik_flip (θ : ℝ × ℝ) : saundersLik (mirror D) θ.swap = saundersLik D θ := Finset.sum_congr rfl fun i _ => saunders_add_flip θ (D i)

/-! ## The normal law over a stretch -/

lemma normal_ratio (x y : ℝ) : normal.f x = normal.f y * exp ((y ^ 2 - x ^ 2) / 2) := by
  change bell x / allArea = bell y / allArea * _
  rw [div_mul_eq_mul_div]; congr 1
  unfold bell; rw [← exp_add]; congr 1; ring

/-- The chance of a short stretch before `z`. -/
lemma normal_before (z : ℝ) {h : ℝ} (hh : 0 < h) : h * (normal.f z * exp (-(h * |z| + h ^ 2 / 2))) ≤ normal.F z - normal.F (z - h) := by
  obtain ⟨c, hc, e⟩ := exists_deriv_eq_slope normal.F (show z - h < z by linarith) (fun x _ => (normal.deriv x).continuousAt.continuousWithinAt) fun x _ => (normal.deriv x).differentiableAt.differentiableWithinAt
  rw [(normal.deriv c).deriv, sub_sub_cancel] at e
  rw [show normal.F z - normal.F (z - h) = h * normal.f c by rw [e]; field_simp]
  refine mul_le_mul_of_nonneg_left ?_ hh.le
  rw [normal_ratio c z]
  refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (normal.pos _).le
  obtain ⟨c1, c2⟩ := hc
  have a := le_abs_self z
  have b := neg_abs_le z
  have : (z - c) * (z + c) ≥ -(h * (2 * |z| + h)) := by
    have t0 : 0 ≤ z - c := by linarith
    have : -(2 * |z| + h) ≤ z + c := by linarith
    nlinarith [abs_nonneg z]
  nlinarith

/-- And of one up to `m ≥ 0`, where the density falls. -/
lemma normal_up_to {c m : ℝ} (hc : 0 ≤ c) (h : c < m) : (m - c) * normal.f m ≤ normal.F m - normal.F c := by
  obtain ⟨x, hx, e⟩ := exists_deriv_eq_slope normal.F h (fun x _ => (normal.deriv x).continuousAt.continuousWithinAt) fun x _ => (normal.deriv x).differentiableAt.differentiableWithinAt
  rw [(normal.deriv x).deriv, eq_div_iff (sub_pos.mpr h).ne'] at e
  rw [← e, mul_comm]
  refine mul_le_mul_of_nonneg_right ?_ (sub_pos.mpr h).le
  rw [normal_ratio x m]
  refine le_mul_of_one_le_right (normal.pos _).le (one_le_exp ?_)
  have := hx.1; have := hx.2; nlinarith

/-! ## The direction -/

/-- `u + v`. -/
def size (θ : ℝ × ℝ) : ℝ := θ.1 + θ.2

/-- The two in shares of it. -/
noncomputable def aim (θ : ℝ × ℝ) : ℝ × ℝ := (θ.1 / size θ, θ.2 / size θ)

lemma place_aim {θ : ℝ × ℝ} (h : 0 < size θ) (y : ℝ) : place θ y = size θ * place (aim θ) y := by
  simp only [place, aim]; have := h.ne'; field_simp

lemma placeSlope_aim {θ : ℝ × ℝ} (h : 0 < size θ) (y : ℝ) : placeSlope θ y = size θ * placeSlope (aim θ) y := by
  simp only [placeSlope, aim]; have := h.ne'; field_simp

/-- The directions there are. -/
def Aims : Set (ℝ × ℝ) := {θ | 0 ≤ θ.1 ∧ 0 ≤ θ.2 ∧ θ.1 + θ.2 = 1}

lemma aim_mem {θ : ℝ × ℝ} (h : θ ∈ Quadrant) : aim θ ∈ Aims := by
  have h3 : 0 < size θ := h.2.2
  exact ⟨div_nonneg h.1 h3.le, div_nonneg h.2.1 h3.le, by simp only [aim]; rw [← add_div]; exact div_self h3.ne'⟩

lemma aims_quadrant {θ : ℝ × ℝ} (h : θ ∈ Aims) : θ ∈ Quadrant := ⟨h.1, h.2.1, by rw [h.2.2]; exact one_pos⟩

lemma aims_compact : IsCompact Aims := by
  refine IsCompact.of_isClosed_subset ((isCompact_Icc (a := (0 : ℝ)) (b := 1)).prod (isCompact_Icc (a := (0 : ℝ)) (b := 1))) ?_ fun θ h => ⟨⟨h.1, by have := h.2.1; have := h.2.2; linarith⟩, h.2.1, by have := h.1; have := h.2.2; linarith⟩
  exact (isClosed_le continuous_const continuous_fst).inter ((isClosed_le continuous_const continuous_snd).inter (isClosed_eq (continuous_fst.add continuous_snd) continuous_const))

lemma place_cont (y : ℝ) : Continuous fun θ => place θ y := by unfold place; fun_prop
lemma placeSlope_cont (y : ℝ) : Continuous fun θ => placeSlope θ y := by unfold placeSlope; fun_prop

/-- No place is further off than this. -/
lemma aim_bound {θ : ℝ × ℝ} (h : θ ∈ Aims) (y : ℝ) : |place θ y| ≤ 2 * placeSlope θ y ∧ 2 * placeSlope θ y ≤ exp (y / 2) + exp (-(y / 2)) := by
  obtain ⟨h1, h2, h3⟩ := h
  have a := exp_pos (y / 2); have b := exp_pos (-(y / 2))
  have p := mul_nonneg h1 a.le; have q := mul_nonneg h2 b.le
  refine ⟨abs_le.mpr ⟨?_, ?_⟩, ?_⟩ <;> simp only [place, placeSlope]
  · linarith
  · linarith
  · nlinarith

section Steep

variable {α : Type*} {u : Filter α} {θ : α → ℝ × ℝ}

/-- What a failure at a known time gains at most: twice the log of `u + v`. -/
lemma known_gains_before (hq : ∀ k, θ k ∈ Quadrant) {d : ℝ × ℝ} (hd : d ∈ Aims) (hW : Tendsto (fun k => size (θ k)) u atTop) (hA : Tendsto (fun k => aim (θ k)) u (𝓝 d)) {row : LineRow} (hL : Fair row) {y : ℝ} (hy : row.seen = .at y) (hly : row.l < y) :
    ∃ C, ∀ᶠ k in u, saundersAdd (θ k) row ≤ row.n * (2 * log (size (θ k)) + C) := by
  obtain ⟨c, hlc, hcy⟩ : ∃ c : ℝ, row.l ≤ c ∧ c < y := by
    obtain ⟨c, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hly
    exact ⟨c, h1.le, EReal.coe_lt_coe_iff.mp h2⟩
  have hyr : (y : EReal) ≤ row.r := by have := hL.last; rwa [LineRow.stops, hy] at this
  set B := exp (y / 2) + exp (-(y / 2)) with hB
  have B0 : 0 < B := by positivity
  set κ := place d y - place d c with hκ
  have κ0 : 0 < κ := sub_pos.mpr (place_mono (aims_quadrant hd) hcy)
  have near : ∀ᶠ k in u, κ / 2 ≤ place (aim (θ k)) y - place (aim (θ k)) c := by
    have := (((place_cont y).tendsto d).comp hA).sub (((place_cont c).tendsto d).comp hA)
    filter_upwards [this.eventually (lt_mem_nhds (show κ / 2 < κ by linarith))] with k hk; exact hk.le
  refine ⟨3 / 2 + log (B ^ 2 / 2), ?_⟩
  filter_upwards [near, hW.eventually_ge_atTop 1, hW.eventually_ge_atTop (1 / B), hW.eventually_ge_atTop (2 / (κ * B))] with k k1 k2 k3 k4
  set W := size (θ k) with hWk
  have W0 : 0 < W := by linarith
  set z := place (θ k) y with hz
  have ez : z = W * place (aim (θ k)) y := place_aim W0 y
  have ec : place (θ k) c = W * place (aim (θ k)) c := place_aim W0 c
  obtain ⟨b1, b2⟩ := aim_bound (aim_mem (hq k)) y
  set h := 1 / (B * W) with hh
  have h0 : 0 < h := by positivity
  have h1 : h * |z| ≤ 1 := by
    rw [hh, ez, abs_mul, abs_of_pos W0, div_mul_eq_mul_div, one_mul, div_le_one (by positivity)]
    have := b1.trans b2; nlinarith
  have h2 : h ≤ 1 := by
    rw [hh, div_le_one (by positivity)]; rw [div_le_iff₀ B0] at k3; linarith
  have h3 : place (θ k) c ≤ z - h := by
    have : h ≤ W * (κ / 2) := by
      have a : 1 / W ≤ 1 := by rw [div_le_one W0]; exact k2
      rw [div_le_iff₀ (by positivity)] at k4
      rw [hh, div_le_iff₀ (by positivity)]
      nlinarith [mul_pos κ0 B0]
    have := mul_le_mul_of_nonneg_left k1 W0.le
    rw [ez, ec]; linarith
  have slope : placeSlope (θ k) y ≤ W * B / 2 := by rw [placeSlope_aim W0]; nlinarith
  have big : h * (normal.f z * exp (-(3 / 2))) ≤ saundersChance (θ k) row.l row.r := by
    have a := normal_before z h0
    have b : exp (-(3 / 2 : ℝ)) ≤ exp (-(h * |z| + h ^ 2 / 2)) := exp_le_exp.mpr (by nlinarith)
    have c1 := (saunders_member (hq k)).mono.monotone hyr
    have c2 := (saunders_member (hq k)).mono.monotone hlc
    have c3 : normal.F (place (θ k) c) ≤ normal.F (z - h) := normal.mono.monotone h3
    change normal.F z ≤ saundersUpTo (θ k) row.r at c1
    change saundersUpTo (θ k) row.l ≤ normal.F (place (θ k) c) at c2
    have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left b (normal.pos z).le) h0.le
    unfold saundersChance; linarith
  have fz := normal.pos z
  have pw := saunders_chance_pos (hq k) hL.window
  have sl := placeSlope_pos (hq k) y
  unfold saundersAdd
  refine mul_le_mul_of_nonneg_left ?_ hL.1.le
  rw [hy]
  change log (normal.f z * placeSlope (θ k) y) - _ ≤ _
  rw [← log_div (mul_pos fz sl).ne' pw.ne']
  have : normal.f z * placeSlope (θ k) y / saundersChance (θ k) row.l row.r ≤ W ^ 2 * (exp (3 / 2) * (B ^ 2 / 2)) := by
    rw [div_le_iff₀ pw]
    refine le_trans ?_ (mul_le_mul_of_nonneg_left big (by positivity))
    have e1 : exp (3 / 2 : ℝ) * exp (-(3 / 2)) = 1 := by rw [← exp_add]; simp
    calc normal.f z * placeSlope (θ k) y ≤ normal.f z * (W * B / 2) := by gcongr
      _ = W ^ 2 * (exp (3 / 2) * exp (-(3 / 2)) * (B ^ 2 / 2)) * (1 / (B * W) * normal.f z) := by rw [e1]; field_simp
      _ = _ := by rw [hh]; ring
  refine (log_le_log (div_pos (mul_pos fz sl) pw) this).trans (le_of_eq ?_)
  rw [log_mul (by positivity) (by positivity), log_mul (exp_pos _).ne' (by positivity), log_exp, log_pow]; push_cast; ring

lemma aim_swap (θ : ℝ × ℝ) : aim θ.swap = (aim θ).swap := by simp only [aim, size, Prod.fst_swap, Prod.snd_swap, Prod.swap_prod_mk]; rw [add_comm]

lemma size_swap (θ : ℝ × ℝ) : size θ.swap = size θ := by simp only [size, Prod.fst_swap, Prod.snd_swap]; ring

lemma quadrant_swap {θ : ℝ × ℝ} (h : θ ∈ Quadrant) : θ.swap ∈ Quadrant := ⟨h.2.1, h.1, by rw [Prod.fst_swap, Prod.snd_swap, add_comm]; exact h.2.2⟩

lemma aims_swap {θ : ℝ × ℝ} (h : θ ∈ Aims) : θ.swap ∈ Aims := ⟨h.2.1, h.1, by rw [Prod.fst_swap, Prod.snd_swap, add_comm]; exact h.2.2⟩

/-- At any place of its window. -/
lemma known_gains (hq : ∀ k, θ k ∈ Quadrant) {d : ℝ × ℝ} (hd : d ∈ Aims) (hW : Tendsto (fun k => size (θ k)) u atTop) (hA : Tendsto (fun k => aim (θ k)) u (𝓝 d)) {row : LineRow} (hL : Fair row) {y : ℝ} (hy : row.seen = .at y) :
    ∃ C, ∀ᶠ k in u, saundersAdd (θ k) row ≤ row.n * (2 * log (size (θ k)) + C) := by
  by_cases h : row.l < y
  · exact known_gains_before hq hd hW hA hL hy h
  · have h2 : (y : EReal) < row.r := (not_lt.mp h).trans_lt hL.window
    obtain ⟨C, hC⟩ := known_gains_before (θ := fun k => (θ k).swap) (row := row.flip) (y := -y) (fun k => quadrant_swap (hq k)) (aims_swap hd) (by simpa only [size_swap] using hW)
      (by simp only [aim_swap]; exact (continuous_swap.tendsto d).comp hA) hL.flip (by simp [LineRow.flip, hy]) (by simp only [LineRow.flip, EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mpr h2)
    refine ⟨C, hC.mono fun k hk => ?_⟩
    rwa [saunders_add_flip, size_swap] at hk

/-- A row that starts inside its window, after a time at which the place tends to more than 0, loses the square of `u + v`. -/
lemma late_loses (hq : ∀ k, θ k ∈ Quadrant) {d : ℝ × ℝ} (hd : d ∈ Aims) (hW : Tendsto (fun k => size (θ k)) u atTop) (hA : Tendsto (fun k => aim (θ k)) u (𝓝 d)) {row : LineRow} (hL : Fair row) {p c : ℝ} (hp : row.starts = p) (hlc : row.l ≤ c)
    (hcp : c < p) (hc : 0 < place d c) : ∃ a C, 0 < a ∧ ∀ᶠ k in u, saundersAdd (θ k) row ≤ row.n * (C - a * size (θ k) ^ 2) := by
  have hpr : (p : EReal) ≤ row.r := by have := hL.order.trans hL.last; rwa [hp] at this
  set B := exp (p / 2) + exp (-(p / 2)) with hB
  have B0 : 0 < B := by positivity
  set κ := (place d p - place d c) / 2 with hκ
  have κ0 : 0 < κ := half_pos (sub_pos.mpr (place_mono (aims_quadrant hd) hcp))
  have near : ∀ᶠ k in u, κ ≤ place (aim (θ k)) p - place (aim (θ k)) c := by
    have := (((place_cont p).tendsto d).comp hA).sub (((place_cont c).tendsto d).comp hA)
    filter_upwards [this.eventually (lt_mem_nhds (show κ < place d p - place d c by linarith))] with k hk; exact hk.le
  have above : ∀ᶠ k in u, 0 < place (aim (θ k)) c := (((place_cont c).tendsto d).comp hA).eventually (lt_mem_nhds hc)
  obtain ⟨g, hg, steep⟩ := TruncatedGather.normal_steep.right
  refine ⟨κ ^ 2 / 8, log (2 / (g * κ) + B / κ), by positivity, ?_⟩
  filter_upwards [near, above, hW.eventually_ge_atTop 1] with k k1 k2 k3
  set W := size (θ k) with hWk
  have W0 : 0 < W := by linarith
  set z := place (θ k) p with hz
  set x := place (θ k) c with hx
  have ez : z = W * place (aim (θ k)) p := place_aim W0 p
  have ec : x = W * place (aim (θ k)) c := place_aim W0 c
  have x0 : 0 < x := by rw [ec]; positivity
  have far : W * κ ≤ z - x := by rw [ez, ec]; have := mul_le_mul_of_nonneg_left k1 W0.le; linarith
  have Wκ : 0 < W * κ := by positivity
  set m := (x + z) / 2 with hm
  have big : W * κ / 2 * normal.f m ≤ saundersChance (θ k) row.l row.r := by
    have a := normal_up_to x0.le (show x < m by simp only [hm]; linarith)
    have c1 := (saunders_member (hq k)).mono.monotone hpr
    have c2 := (saunders_member (hq k)).mono.monotone hlc
    have c3 : normal.F m ≤ normal.F z := normal.mono.monotone (by simp only [hm]; linarith)
    change normal.F z ≤ saundersUpTo (θ k) row.r at c1
    change saundersUpTo (θ k) row.l ≤ normal.F x at c2
    have := mul_le_mul_of_nonneg_right (show W * κ / 2 ≤ m - x by simp only [hm]; linarith) (normal.pos m).le
    unfold saundersChance; linarith
  have less : normal.f z ≤ normal.f m * exp (-(κ ^ 2 / 8 * W ^ 2)) := by
    rw [normal_ratio z m]
    refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (normal.pos _).le
    have a : W * κ / 2 ≤ z - m := by simp only [hm]; linarith
    have b : z - m ≤ z + m := by simp only [hm]; linarith
    nlinarith
  obtain ⟨-, b2⟩ := aim_bound (aim_mem (hq k)) p
  have slope : placeSlope (θ k) p ≤ W * B / 2 := by rw [placeSlope_aim W0]; nlinarith
  have pw := saunders_chance_pos (hq k) hL.window
  have fm := normal.pos m
  have ps : 0 < saundersSeen (θ k) row.seen ∧ saundersSeen (θ k) row.seen ≤ normal.f z * (1 / g + W * B / 2) := by
    cases es : row.seen with
    | «at» y =>
      obtain rfl : y = p := by rw [LineRow.starts, es] at hp; exact EReal.coe_eq_coe_iff.mp hp
      refine ⟨mul_pos (normal.pos _) (placeSlope_pos (hq k) y), mul_le_mul_of_nonneg_left ?_ (normal.pos _).le⟩
      have : 0 < 1 / g := by positivity
      linarith
    | within p' q =>
      obtain rfl : p' = p := by rw [LineRow.starts, es] at hp; exact hp
      refine ⟨saunders_chance_pos (hq k) (hL.range _ _ es), ?_⟩
      have a := steep z (by linarith)
      have b := (saunders_member (hq k)).le_one q
      change saundersUpTo (θ k) q ≤ 1 at b
      have c : saundersSeen (θ k) (.within p q) ≤ 1 - normal.F z := by simp only [saundersSeen, saundersChance, saundersUpTo_coe]; linarith
      refine c.trans ?_
      have : 1 - normal.F z ≤ normal.f z * (1 / g) := by rw [mul_one_div, le_div_iff₀ hg]; linarith
      have := mul_nonneg (normal.pos z).le (show 0 ≤ W * B / 2 by positivity)
      linarith
  unfold saundersAdd
  refine mul_le_mul_of_nonneg_left ?_ hL.1.le
  rw [← log_div ps.1.ne' pw.ne']
  have : saundersSeen (θ k) row.seen / saundersChance (θ k) row.l row.r ≤ (2 / (g * κ) + B / κ) * exp (-(κ ^ 2 / 8 * W ^ 2)) := by
    rw [div_le_iff₀ pw]
    refine le_trans ?_ (mul_le_mul_of_nonneg_left big (by positivity))
    have E := exp_pos (-(κ ^ 2 / 8 * W ^ 2))
    calc saundersSeen (θ k) row.seen ≤ normal.f m * exp (-(κ ^ 2 / 8 * W ^ 2)) * (1 / g + W * B / 2) := ps.2.trans (mul_le_mul_of_nonneg_right less (by positivity))
      _ ≤ normal.f m * exp (-(κ ^ 2 / 8 * W ^ 2)) * (W * (1 / g + B / 2)) := by
          refine mul_le_mul_of_nonneg_left ?_ (by positivity)
          have : 1 / g ≤ W * (1 / g) := le_mul_of_one_le_left (by positivity) k3
          linarith
      _ = _ := by field_simp
  refine (log_le_log (div_pos ps.1 pw) this).trans (le_of_eq ?_)
  rw [log_mul (by positivity) (exp_pos _).ne', log_exp]; ring

/-- One such row is enough. -/
lemma late_impossible [u.NeBot] (hD : ∀ i, Fair (D i)) (hq : ∀ k, θ k ∈ Quadrant) {d : ℝ × ℝ} (hd : d ∈ Aims) (hW : Tendsto (fun k => size (θ k)) u atTop) (hA : Tendsto (fun k => aim (θ k)) u (𝓝 d)) {M : ℝ}
    (hM : ∀ᶠ k in u, M ≤ saundersLik D (θ k)) {j : ι} {p c : ℝ} (hp : (D j).starts = p) (hlc : (D j).l ≤ c) (hcp : c < p) (hc : 0 < place d c) : False := by
  classical
  set N := ∑ i, (D i).n with hN
  let g : ι → α → ℝ := fun i k => saundersAdd (θ k) (D i) - (D i).n * (2 * log (size (θ k))) + (if i = j then N * (2 * log (size (θ k))) else 0)
  have sum : ∀ k, ∑ i, g i k = saundersLik D (θ k) := fun k => by
    simp only [g]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_ite_eq' Finset.univ j, if_pos (Finset.mem_univ j), ← Finset.sum_mul, ← hN, sub_add_cancel]; rfl
  have hlost : Tendsto (g j) u atBot := by
    obtain ⟨a, C, ha, h⟩ := late_loses hq hd hW hA (hD j) hp hlc hcp hc
    have hn := (hD j).1
    have lim : Tendsto (fun W : ℝ => W ^ 2 * (-((D j).n * a) + (N - (D j).n) * (log (W ^ 2) / W ^ 2)) + (D j).n * C) atTop atBot := by
      have s : Tendsto (fun W : ℝ => W ^ 2) atTop atTop := tendsto_pow_atTop two_ne_zero
      have l := ((isLittleO_log_id_atTop.tendsto_div_nhds_zero.comp s).const_mul (N - (D j).n)).const_add (-((D j).n * a))
      rw [mul_zero, add_zero] at l
      exact tendsto_atBot_add_const_right _ _ (s.atTop_mul_neg (neg_neg_of_pos (mul_pos hn ha)) l)
    refine tendsto_atBot_mono' u ?_ (lim.comp hW)
    filter_upwards [h, hW.eventually_gt_atTop 0] with k k1 k2
    simp only [g, if_true, Function.comp_apply]
    have : (size (θ k)) ^ 2 * (-((D j).n * a) + (N - (D j).n) * (log (size (θ k) ^ 2) / size (θ k) ^ 2)) = -((D j).n * a) * size (θ k) ^ 2 + (N - (D j).n) * log (size (θ k) ^ 2) := by field_simp
    rw [this, log_pow]; push_cast; linarith
  have key : ∀ i, ∃ G, i ≠ j → Under u (g i) G := fun i => by
    by_cases hij : i = j
    · exact ⟨0, fun h => absurd hij h⟩
    by_cases hk : ∃ y, (D i).seen = .at y
    · obtain ⟨y, hy⟩ := hk
      obtain ⟨C, h⟩ := known_gains hq hd hW hA (hD i) hy
      refine ⟨(D i).n * C, fun _ => under_le ?_⟩
      filter_upwards [h] with k hk
      simp only [g, if_neg hij]; linarith
    · refine ⟨0, fun _ => under_le ?_⟩
      filter_upwards [hW.eventually_ge_atTop 1] with k hk'
      have := saunders_range_le (hq k) (hD i) fun y e => hk ⟨y, e⟩
      have := mul_nonneg (hD i).1.le (mul_nonneg zero_le_two (log_nonneg hk'))
      simp only [g, if_neg hij]; linarith
  choose G hG using key
  refine none_lost (g := g) (G := G) (fun i => ?_) (hM.mono fun k hk => by rw [sum]; exact hk) j hlost
  by_cases hij : i = j
  · rw [hij]; exact hlost.under_bot _
  · exact hG i hij

/-- And the mirror image. -/
lemma early_impossible [u.NeBot] (hD : ∀ i, Fair (D i)) (hq : ∀ k, θ k ∈ Quadrant) {d : ℝ × ℝ} (hd : d ∈ Aims) (hW : Tendsto (fun k => size (θ k)) u atTop) (hA : Tendsto (fun k => aim (θ k)) u (𝓝 d)) {M : ℝ}
    (hM : ∀ᶠ k in u, M ≤ saundersLik D (θ k)) {j : ι} {q c : ℝ} (hp : (D j).stops = q) (hcr : (c : EReal) ≤ (D j).r) (hqc : q < c) (hc : place d c < 0) : False := by
  refine late_impossible (D := mirror D) (θ := fun k => (θ k).swap) (d := d.swap) (j := j) (p := -q) (c := -c) (fun i => (hD i).flip) (fun k => quadrant_swap (hq k)) (aims_swap hd) (by simpa only [size_swap] using hW)
    (by simp only [aim_swap]; exact (continuous_swap.tendsto d).comp hA) (hM.mono fun k hk => by rwa [saunders_lik_flip]) ?_ ?_ (by linarith) ?_
  · rw [mirror, flip_starts, hp]; rfl
  · simp only [mirror, LineRow.flip, EReal.coe_neg]; exact EReal.neg_le_neg_iff.mpr hcr
  · rw [place_swap]; linarith

end Steep

/-- **Members with `u + v` ever larger** end no higher than `T`, where one time is touched from both sides, and else at minus infinity. -/
theorem saunders_steep {α : Type*} {u : Ultrafilter α} {θ : α → ℝ × ℝ} (hD : Data D) (hN : NoTime D) (hq : ∀ k, θ k ∈ Quadrant) (hW : Tendsto (fun k => size (θ k)) u atTop) {M : ℝ} (hM : ∀ᶠ k in (u : Filter α), M ≤ saundersLik D (θ k)) :
    ∃ c : ℝ, Touched D c ∧ M ≤ split (endWeight D c) (startWeight D c) := by
  have hF := fun i => (hD.legal i).fair
  obtain ⟨d, hd, hA⟩ := aims_compact.ultrafilter_le_nhds (u.map fun k => aim (θ k)) (by
    rw [le_principal_iff]; exact Eventually.of_forall (f := (u : Filter α)) (p := fun k => aim (θ k) ∈ Aims) fun k => aim_mem (hq k))
  have hA : Tendsto (fun k => aim (θ k)) u (𝓝 d) := hA
  have mono := place_mono (aims_quadrant hd)
  obtain ⟨i, j, p, q, hqp, hp, hlp, hq', hqr, hN⟩ : ∃ i j, ∃ p q : ℝ, q ≤ p ∧ (D i).starts = p ∧ (D i).l < p ∧ (D j).stops = q ∧ (q : EReal) < (D j).r ∧ (q < p ∨ (p = q ∧ Touched D p)) := by
    obtain ⟨i, j, p, q, h1, h2, h3, h4, h5, h6⟩ := no_time_rows hD hN
    rcases h6 with h6 | h6
    · obtain ⟨i, j, p, q, h1, h2, h3, h4, h5⟩ := TruncatedFour.apart_rows hD.legal h6
      exact ⟨i, j, p, q, h1.le, h2, h3, h4, h5, .inl h1⟩
    · exact ⟨i, j, p, q, h1, h2, h3, h4, h5, .inr h6⟩
  -- before `p` no place is above 0, after `q` none below
  have low : ∀ x < p, place d x < 0 := fun x hx => by
    by_contra h
    obtain ⟨c, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hlp
    have h2 := EReal.coe_lt_coe_iff.mp h2
    have h3 : x < (max x c + p) / 2 := by have := le_max_left x c; linarith
    have h4 : max x c < p := max_lt hx h2
    refine late_impossible hF hq hd hW hA hM hp (c := (max x c + p) / 2) ?_ (by linarith) ((not_lt.mp h).trans_lt (mono h3))
    exact h1.le.trans (EReal.coe_le_coe_iff.mpr (by have := le_max_right x c; linarith))
  have high : ∀ x > q, 0 < place d x := fun x hx => by
    by_contra h
    obtain ⟨c, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hqr
    have h1 := EReal.coe_lt_coe_iff.mp h1
    have h3 : (min x c + q) / 2 < x := by have := min_le_left x c; have : q < x := hx; linarith
    have h4 : q < min x c := lt_min hx h1
    refine early_impossible hF hq hd hW hA hM hq' (c := (min x c + q) / 2) ?_ (by linarith) ((mono h3).trans_le (not_lt.mp h))
    exact (EReal.coe_le_coe_iff.mpr (by have := min_le_right x c; linarith)).trans h2.le
  rcases hN with hN | ⟨rfl, hc⟩
  · exact absurd ((low _ (show (p + q) / 2 < p by linarith)).trans (high _ (show q < (p + q) / 2 by linarith))) (lt_irrefl _)
  · refine ⟨p, hc, members_gather_ceiling (u := (u : Filter α)) (M := fun k => saunders_member (hq k)) hD hc (fun x hx => ?_) (fun x hx => ?_) (hM.mono fun k hk => by rwa [saunders_member_lik])⟩
    · refine normal.low.comp ?_
      have := hW.atTop_mul_neg (low x hx) (((place_cont x).tendsto d).comp hA)
      refine this.congr fun k => (place_aim (hq k).2.2 x).symm
    · refine normal.high.comp ?_
      have := hW.atTop_mul_pos (high x hx) (((place_cont x).tendsto d).comp hA)
      refine this.congr fun k => (place_aim (hq k).2.2 x).symm

end Surpyval.TruncatedSaunders
