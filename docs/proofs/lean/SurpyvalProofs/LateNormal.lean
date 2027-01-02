import SurpyvalProofs.NormalHazard
import SurpyvalProofs.NormalRegression
import SurpyvalProofs.Existence

/-!
# A LogNormal with late entry: when there is a best answer

Theorem 7 of `docs/proofs/truncated.rst` for the LogNormal, with Corollary 2. Every row is a failure at a known age or a unit still running, at least one is a
failure, and no window has an end; units came under watch at ages of their own.

* `lognormal_best_iff_late`: if every unit came late, there is a best answer exactly if the mean log age of the failures is later than the middle of the time
  watched, on the log of the age, and no one age explains every row. It is the condition of the Weibull (`best_iff_late`).
* `lognormal_best_iff_from_start`: if some unit was watched from the start, exactly if no one age explains every row.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The cumulative hazard -/

/-- Minus the log of the area above `z`: its slope is `hazN`. -/
noncomputable def cumN (z : ℝ) : ℝ := -log (tailN z)

lemma hasDeriv_cumN (z : ℝ) : HasDerivAt cumN (hazN z) z := by
  refine ((hasDeriv_tailN z).log (tailN_pos z).ne').neg.congr_deriv ?_
  unfold hazN; ring

lemma cumN_mono : StrictMono cumN := strictMono_of_deriv_pos fun z => by rw [(hasDeriv_cumN z).deriv]; exact hazN_pos z

lemma cumN_ge (z : ℝ) : -log allArea ≤ cumN z :=
  neg_le_neg (log_le_log (tailN_pos z) (by unfold tailN; linarith [area_pos z]))

lemma continuous_cumN : Continuous cumN := continuous_iff_continuousAt.mpr fun z => (hasDeriv_cumN z).continuousAt

lemma continuous_hazN : Continuous hazN := continuous_iff_continuousAt.mpr fun z => (hasDeriv_hazN z).continuousAt

/-- Between two points the cumulative hazard grows by more than under any tangent of the hazard. -/
lemma cumN_gap {x y : ℝ} (hxy : x < y) (z0 : ℝ) :
    hazN z0 * (y - x) + hazN z0 * (hazN z0 - z0) * ((y - z0) ^ 2 - (x - z0) ^ 2) / 2 < cumN y - cumN x := by
  set s := hazN z0 * (hazN z0 - z0)
  set F : ℝ → ℝ := fun t => cumN t - hazN z0 * t - s * (t - z0) ^ 2 / 2 with hF
  have d : ∀ t, HasDerivAt F (hazN t - hazN z0 - s * (t - z0)) t := fun t => by
    have h1 := ((((hasDerivAt_id t).sub_const z0).pow 2).const_mul s).div_const 2
    exact (((hasDeriv_cumN t).sub ((hasDerivAt_id t).const_mul (hazN z0))).sub h1).congr_deriv (by simp only [id]; ring)
  have mono : Monotone F := monotone_of_deriv_nonneg (fun t => (d t).differentiableAt) fun t => by
    rw [(d t).deriv]; linarith [(hazN_tangent t z0).1]
  -- strictly, as the slope is 0 at one point only
  obtain ⟨c, hc1, hc2, hne⟩ : ∃ c, x < c ∧ c < y ∧ c ≠ z0 := by
    by_cases h : (x + y) / 2 = z0
    · exact ⟨(3 * x + y) / 4, by linarith, by linarith, by intro h'; linarith⟩
    · exact ⟨(x + y) / 2, by linarith, by linarith, h⟩
  have strict : F x < F y := by
    refine lt_of_le_of_ne (mono hxy.le) fun heq => ?_
    have const : ∀ t ∈ Ioo x y, F t = F x := fun t ht => le_antisymm ((mono ht.2.le).trans heq.ge) (mono ht.1.le)
    have h0 : HasDerivAt F 0 c := (hasDerivAt_const c (F x)).congr_of_eventuallyEq (by
      filter_upwards [Ioo_mem_nhds hc1 hc2] with t ht using const t ht)
    have := (d c).unique h0
    linarith [(hazN_tangent c z0).2 hne]
  simp only [hF] at strict
  linarith

/-! ## The units, on the log of the age -/

/-- A unit watched from `u` to `y`, of the weight `n`; `f` is `n` if it failed at `y`, and 0 if not. -/
structure Watch where
  n : ℝ
  f : ℝ
  u : ℝ
  y : ℝ

def Watch.Legal (w : Watch) : Prop := 0 < w.n ∧ (w.f = 0 ∨ w.f = w.n) ∧ w.u < w.y

/-- What a unit adds, for the normal law whose hazard at `v` is `a * hazN (a * v + b)`. -/
noncomputable def Watch.adds (a b : ℝ) (w : Watch) : ℝ :=
  w.f * (log a + log (hazN (a * w.y + b))) - w.n * (cumN (a * w.y + b) - cumN (a * w.u + b))

noncomputable def allAdd (ws : List Watch) (a b : ℝ) : ℝ := (ws.map (Watch.adds a b)).sum

/-- The weight of the failures. -/
noncomputable def failW (ws : List Watch) : ℝ := (ws.map Watch.f).sum
/-- The sum of their log ages. -/
noncomputable def failY (ws : List Watch) : ℝ := (ws.map fun w => w.f * w.y).sum
/-- The time watched. -/
noncomputable def timeW (ws : List Watch) : ℝ := (ws.map fun w => w.n * (w.y - w.u)).sum
/-- The integral of the log age over the time watched. -/
noncomputable def timeV (ws : List Watch) : ℝ := (ws.map fun w => w.n * ((w.y ^ 2 - w.u ^ 2) / 2)).sum

section Bounds

variable {ws : List Watch}

lemma failW_nonneg (h : ∀ w ∈ ws, w.Legal) : 0 ≤ failW ws := by
  refine List.sum_nonneg fun x hx => ?_
  obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
  obtain ⟨h1, h2, -⟩ := h w hw
  rcases h2 with h2 | h2 <;> rw [h2]
  exact h1.le

lemma timeW_pos (h : ∀ w ∈ ws, w.Legal) (hne : ws ≠ []) : 0 < timeW ws := by
  cases ws with
  | nil => exact absurd rfl hne
  | cons w l =>
    have h1 := h w List.mem_cons_self
    have h2 : 0 ≤ timeW l := by
      refine List.sum_nonneg fun x hx => ?_
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
      obtain ⟨h1, -, h3⟩ := h w (List.mem_cons_of_mem _ hw)
      exact mul_nonneg h1.le (sub_nonneg.mpr h3.le)
    have := mul_pos h1.1 (sub_pos.mpr h1.2.2)
    simp only [timeW, List.map_cons, List.sum_cons] at h2 ⊢
    linarith

/-- **From above** by the hazard at two points `p` and `q`: with the mean of the failures for `p` and the middle of the time watched for `q` the two sums with
`p` and `q` are gone. -/
lemma allAdd_le (h : ∀ w ∈ ws, w.Legal) {a : ℝ} (ha : 0 < a) (b p q : ℝ) :
    allAdd ws a b ≤ failW ws * (log a + log (hazN (a * p + b))) + (hazN (a * p + b) - (a * p + b)) * a * (failY ws - p * failW ws) -
      a * hazN (a * q + b) * timeW ws - a ^ 2 * (hazN (a * q + b) * (hazN (a * q + b) - (a * q + b))) * (timeV ws - q * timeW ws) ∧
    (ws ≠ [] → allAdd ws a b < failW ws * (log a + log (hazN (a * p + b))) + (hazN (a * p + b) - (a * p + b)) * a * (failY ws - p * failW ws) -
      a * hazN (a * q + b) * timeW ws - a ^ 2 * (hazN (a * q + b) * (hazN (a * q + b) - (a * q + b))) * (timeV ws - q * timeW ws)) := by
  have one : ∀ w : Watch, w.Legal → w.adds a b < w.f * (log a + log (hazN (a * p + b))) +
      (hazN (a * p + b) - (a * p + b)) * a * (w.f * w.y - p * w.f) - a * hazN (a * q + b) * (w.n * (w.y - w.u)) -
      a ^ 2 * (hazN (a * q + b) * (hazN (a * q + b) - (a * q + b))) * (w.n * ((w.y ^ 2 - w.u ^ 2) / 2) - q * (w.n * (w.y - w.u))) := by
    rintro ⟨n, f, u, y⟩ ⟨hn, hf, huy⟩
    simp only at hn hf huy
    have k1 := log_hazN_tangent (a * y + b) (a * p + b)
    have k2 := cumN_gap (x := a * u + b) (y := a * y + b) (by linarith [mul_lt_mul_of_pos_left huy ha]) (a * q + b)
    have hf0 : 0 ≤ f := by rcases hf with rfl | rfl; exacts [le_rfl, hn.le]
    have k3 := mul_le_mul_of_nonneg_left k1 hf0
    have k4 := mul_lt_mul_of_pos_left k2 hn
    unfold Watch.adds
    simp only
    nlinarith [k3, k4]
  induction ws with
  | nil => simp [allAdd, failW, failY, timeW, timeV]
  | cons w l ih =>
    have h1 := one w (h w List.mem_cons_self)
    have h2 := (ih fun w hw => h w (List.mem_cons_of_mem _ hw)).1
    have key : allAdd (w :: l) a b < failW (w :: l) * (log a + log (hazN (a * p + b))) +
        (hazN (a * p + b) - (a * p + b)) * a * (failY (w :: l) - p * failW (w :: l)) - a * hazN (a * q + b) * timeW (w :: l) -
        a ^ 2 * (hazN (a * q + b) * (hazN (a * q + b) - (a * q + b))) * (timeV (w :: l) - q * timeW (w :: l)) := by
      simp only [allAdd, failW, failY, timeW, timeV, List.map_cons, List.sum_cons] at h2 ⊢
      linarith
    exact ⟨key.le, fun _ => key⟩

/-- `D log X - T X` is highest at `X = D / T`. -/
lemma log_line_le {D T X : ℝ} (hD : 0 < D) (hT : 0 < T) (hX : 0 < X) : D * log X - T * X ≤ D * log (D / T) - D := by
  have h := log_le_sub_one_of_pos (div_pos (mul_pos hT hX) hD)
  rw [log_div (by positivity) hD.ne', log_mul hT.ne' hX.ne'] at h
  rw [log_div hD.ne' hT.ne']
  have h2 := mul_le_mul_of_nonneg_left h hD.le
  have : D * (T * X / D - 1) = T * X - D := by field_simp
  linarith

/-- The value that the likelihood tends to as the hazard becomes constant, at the best constant. -/
noncomputable def flatBest (ws : List Watch) : ℝ := failW ws * log (failW ws / timeW ws) - failW ws

/-- If the failures are on average not later than the middle of the time watched, no normal law reaches `flatBest`. -/
lemma not_above_flat (h : ∀ w ∈ ws, w.Legal) (hne : ws ≠ []) (hd : 0 < failW ws) (hm : failY ws / failW ws ≤ timeV ws / timeW ws) {a : ℝ} (ha : 0 < a)
    (b : ℝ) : allAdd ws a b < flatBest ws := by
  have hT := timeW_pos h hne
  have k := (allAdd_le h ha b (failY ws / failW ws) (timeV ws / timeW ws)).2 hne
  rw [div_mul_cancel₀ _ hd.ne', div_mul_cancel₀ _ hT.ne', sub_self, sub_self, mul_zero, mul_zero, add_zero, sub_zero] at k
  set M := timeV ws / timeW ws
  have hh := hazN_pos (a * M + b)
  have k1 := log_le_log (hazN_pos _) (hazN_mono.monotone (show a * (failY ws / failW ws) + b ≤ a * M + b by
    linarith [mul_le_mul_of_nonneg_left hm ha.le]))
  have k2 := mul_le_mul_of_nonneg_left k1 hd.le
  have k3 := log_line_le hd hT (mul_pos ha hh)
  rw [log_mul ha.ne' hh.ne'] at k3
  unfold flatBest; linarith

lemma hazN_lip {x y : ℝ} (hxy : x ≤ y) : hazN y ≤ hazN x + (y - x) := by
  have : Antitone fun z => hazN z - z := antitone_of_deriv_nonpos (fun y => ((hasDeriv_hazN y).sub (hasDerivAt_id y)).differentiableAt) fun y => by
    have h2 : deriv (fun y => hazN y - y) y = hazN y * (hazN y - y) - 1 := ((hasDeriv_hazN y).sub (hasDerivAt_id y)).deriv
    show deriv (fun y => hazN y - y) y ≤ 0
    rw [h2]; linarith [(hazN_slope y).2]
  have := this hxy
  simp only at this; linarith

/-- A bound that is close to `flatBest` for a small `a`, with the hazard `X` at the mean of the failures. -/
lemma near_flat (h : ∀ w ∈ ws, w.Legal) (hne : ws ≠ []) (hd : 0 < failW ws) {δ : ℝ} (hδ : 0 < δ)
    (hm : failY ws / failW ws = timeV ws / timeW ws + δ) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    allAdd ws a b ≤ failW ws * log (a * hazN (a * (failY ws / failW ws) + b)) - timeW ws * (a * hazN (a * (failY ws / failW ws) + b)) +
      timeW ws * (a ^ 2 * δ) := by
  have hT := timeW_pos h hne
  have k := (allAdd_le h ha b (failY ws / failW ws) (timeV ws / timeW ws)).1
  rw [div_mul_cancel₀ _ hd.ne', div_mul_cancel₀ _ hT.ne', sub_self, sub_self, mul_zero, mul_zero, add_zero, sub_zero] at k
  have k1 := hazN_lip (show a * (timeV ws / timeW ws) + b ≤ a * (failY ws / failW ws) + b by rw [hm]; nlinarith)
  rw [log_mul ha.ne' (hazN_pos _).ne']
  have k2 : a * (failY ws / failW ws) + b - (a * (timeV ws / timeW ws) + b) = a * δ := by rw [hm]; ring
  rw [k2] at k1
  have k3 := mul_le_mul_of_nonneg_left k1 (mul_pos hT ha).le
  nlinarith [k3]

/-! ## Members near the flat law -/

/-- A bound from below at `a = √e`, `b = H / √e`. -/
noncomputable def lowW (H e : ℝ) (w : Watch) : ℝ :=
  w.f * log (H + e * w.y + e / (H + e * w.y) - 3 * e ^ 2 / (H + e * w.y) ^ 3) -
    w.n * (H * (w.y - w.u) + e * ((w.y ^ 2 - w.u ^ 2) / 2) + e * (w.y - w.u) / (H + e * w.u) +
      e ^ 2 * (2 * H * (w.y - w.u) + e * (w.y ^ 2 - w.u ^ 2)) / ((H + e * w.u) ^ 2 * (H + e * w.y) ^ 2))

lemma hasDeriv_lowW {H : ℝ} (hH : 0 < H) (w : Watch) : HasDerivAt (fun e => lowW H e w)
    (w.f * ((w.y + 1 / H) / H) - w.n * ((w.y ^ 2 - w.u ^ 2) / 2 + (w.y - w.u) / H)) 0 := by
  have hl : ∀ c : ℝ, HasDerivAt (fun e : ℝ => H + e * c) c 0 := fun c => by
    simpa using ((hasDerivAt_id (0:ℝ)).mul_const c).const_add H
  have id0 := hasDerivAt_id (0:ℝ)
  have ne : ∀ c : ℝ, H + 0 * c ≠ 0 := fun c => by rw [zero_mul, add_zero]; exact hH.ne'
  have h1 := ((hl w.y).add (id0.div (hl w.y) (ne _))).sub ((((id0.pow 2).const_mul 3)).div ((hl w.y).pow 3) (pow_ne_zero 3 (ne _)))
  have h2 := (h1.log (by
    simp only [Pi.add_apply, Pi.sub_apply, Pi.div_apply, Pi.pow_apply, id]
    simpa using hH.ne')).const_mul w.f
  have h3 := ((id0.pow 2).mul (((id0.mul_const (w.y ^ 2 - w.u ^ 2)).const_add (2 * H * (w.y - w.u))))).div
    (((hl w.u).pow 2).mul ((hl w.y).pow 2)) (mul_ne_zero (pow_ne_zero 2 (ne _)) (pow_ne_zero 2 (ne _)))
  have h4 := ((((id0.mul_const ((w.y ^ 2 - w.u ^ 2) / 2)).const_add (H * (w.y - w.u))).add
    ((id0.mul_const (w.y - w.u)).div (hl w.u) (ne _))).add h3).const_mul w.n
  refine (h2.sub h4).congr_deriv ?_
  simp only [Pi.add_apply, Pi.sub_apply, Pi.div_apply, Pi.mul_apply, Pi.pow_apply, id]
  have := hH.ne'
  simp
  field_simp

/-- The cumulative hazard far out. -/
lemma cumN_far {x y : ℝ} (hx : 2 ≤ x) (hxy : x ≤ y) :
    cumN y - cumN x ≤ (y ^ 2 - x ^ 2) / 2 + (y - x) / x + (y ^ 2 - x ^ 2) / (x ^ 2 * y ^ 2) := by
  have hx0 : 0 < x := by linarith
  have hy0 : 0 < y := by linarith
  have d : ∀ z : ℝ, 0 < z → HasDerivAt (fun z => z ^ 2 / 2 + log z - 1 / z ^ 2 - cumN z) (z + 1 / z + 2 / z ^ 3 - hazN z) z := fun z hz => by
    have h1 := ((((hasDerivAt_pow 2 z).div_const 2).add (hasDerivAt_log hz.ne')).sub (hasDeriv_invPow 2 hz)).sub (hasDeriv_cumN z)
    refine h1.congr_deriv ?_
    push_cast; simp only [pow_one]; field_simp; ring
  have mono : MonotoneOn (fun z => z ^ 2 / 2 + log z - 1 / z ^ 2 - cumN z) (Ici 2) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 2) (fun z hz => (d z (by linarith [mem_Ici.mp hz])).continuousAt.continuousWithinAt)
      (fun z hz => (d z (by linarith [mem_Ici.mp (interior_subset hz)])).differentiableAt.differentiableWithinAt) fun z hz => ?_
    have hz : 2 ≤ z := interior_subset hz
    rw [(d z (by linarith)).deriv]; linarith [(hazN_far hz).2]
  have k := mono (mem_Ici.mpr hx) (mem_Ici.mpr (hx.trans hxy)) hxy
  simp only at k
  have k1 := log_le_sub_one_of_pos (div_pos hy0 hx0)
  rw [log_div hy0.ne' hx0.ne'] at k1
  have e1 : (y - x) / x = y / x - 1 := by field_simp
  have e2 : (y ^ 2 - x ^ 2) / (x ^ 2 * y ^ 2) = 1 / x ^ 2 - 1 / y ^ 2 := by field_simp
  rw [e1, e2]; linarith

lemma lowW_le {H : ℝ} (hH : 0 < H) {w : Watch} (hw : w.Legal) : ∀ᶠ e in 𝓝[>] (0:ℝ), lowW H e w ≤ w.adds (√e) (H / √e) := by
  obtain ⟨n, f, u, y⟩ := w
  obtain ⟨hn, hf, huy⟩ := hw
  simp only at hn hf huy
  have hf0 : 0 ≤ f := by rcases hf with rfl | rfl; exacts [le_rfl, hn.le]
  have cl : ∀ c : ℝ, Tendsto (fun e : ℝ => H + e * c) (𝓝[>] 0) (𝓝 H) := fun c => by
    have : Continuous fun e : ℝ => H + e * c := by fun_prop
    have h := this.tendsto 0
    rw [zero_mul, add_zero] at h
    exact h.mono_left nhdsWithin_le_nhds
  have small : ∀ᶠ e in 𝓝[>] (0:ℝ), e < min 1 (H ^ 2 / 16) :=
    (gt_mem_nhds (show (0:ℝ) < min 1 (H ^ 2 / 16) by positivity)).filter_mono nhdsWithin_le_nhds
  filter_upwards [self_mem_nhdsWithin, small, (cl u).eventually (lt_mem_nhds (half_lt_self hH)), (cl y).eventually (lt_mem_nhds (half_lt_self hH))]
    with e he hsm hu hy
  have he : 0 < e := he
  set a := √e with ha
  have ha0 : 0 < a := sqrt_pos.mpr he
  have hae : a ^ 2 = e := sq_sqrt he.le
  have e1 := hsm.trans_le (min_le_left _ _)
  have e2 := hsm.trans_le (min_le_right _ _)
  have ha4 : a ≤ H / 4 := by
    refine le_of_lt (lt_of_pow_lt_pow_left₀ 2 (by positivity) ?_)
    rw [hae]; linarith [show (H / 4) ^ 2 = H ^ 2 / 16 by ring]
  -- the point `a v + H / a` is `(H + e v) / a`
  have pt : ∀ v, a * v + H / a = (H + e * v) / a := fun v => by rw [← hae]; field_simp; ring
  have big : ∀ v, H / 2 < H + e * v → 2 ≤ (H + e * v) / a := fun v hv => by rw [le_div_iff₀ ha0]; linarith
  have pu := big u hu
  have py := big y hy
  have u0 : 0 < H + e * u := by linarith
  have y0 : 0 < H + e * y := by linarith
  have h1 := (hazN_far py).1
  have h2 := cumN_far pu (div_le_div_of_nonneg_right (by nlinarith : H + e * u ≤ H + e * y) ha0.le)
  unfold lowW Watch.adds
  simp only
  rw [pt, pt]
  refine sub_le_sub (mul_le_mul_of_nonneg_left ?_ hf0) (mul_le_mul_of_nonneg_left (h2.trans (le_of_eq ?_)) hn.le)
  · rw [← log_mul ha0.ne' (hazN_pos _).ne']
    have k : H + e * y + e / (H + e * y) - 3 * e ^ 2 / (H + e * y) ^ 3 = a * ((H + e * y) / a + 1 / ((H + e * y) / a) - 3 / ((H + e * y) / a) ^ 3) := by
      rw [← hae]; rw [← hae] at y0; field_simp
    rw [k]
    refine log_le_log (mul_pos ha0 ?_) (mul_le_mul_of_nonneg_left h1 ha0.le)
    have p1 : 0 < 1 / ((H + e * y) / a) := by positivity
    have p2 : 3 / ((H + e * y) / a) ^ 3 ≤ (H + e * y) / a := by
      rw [div_le_iff₀ (by positivity)]
      have := pow_le_pow_left₀ (by norm_num) py 4
      nlinarith
    linarith
  · rw [← hae] at u0 y0 ⊢
    field_simp
    ring

lemma lowW_sum {H : ℝ} (hH : 0 < H) (h : ∀ w ∈ ws, w.Legal) :
    (∀ᶠ e in 𝓝[>] (0:ℝ), (ws.map (lowW H e)).sum ≤ allAdd ws (√e) (H / √e)) ∧
      HasDerivAt (fun e => (ws.map (lowW H e)).sum) (failY ws / H + failW ws / H ^ 2 - timeV ws - timeW ws / H) 0 ∧
      (ws.map (lowW H 0)).sum = failW ws * log H - H * timeW ws := by
  induction ws with
  | nil => exact ⟨by simp [allAdd], by simpa [failY, failW, timeV, timeW] using hasDerivAt_const (0:ℝ) (0:ℝ), by simp [failW, timeW]⟩
  | cons w l ih =>
    obtain ⟨h1, h2, h3⟩ := ih fun w hw => h w (List.mem_cons_of_mem _ hw)
    refine ⟨?_, ?_, ?_⟩
    · filter_upwards [h1, lowW_le hH (h w List.mem_cons_self)] with e k1 k2
      simp only [allAdd, List.map_cons, List.sum_cons] at k1 ⊢; linarith
    · simp only [failY, failW, timeV, timeW, List.map_cons, List.sum_cons] at h2 ⊢
      refine ((hasDeriv_lowW hH w).add h2).congr_deriv ?_
      field_simp; ring
    · simp only [failW, timeW, List.map_cons, List.sum_cons] at h3 ⊢
      rw [h3]; unfold lowW; simp; ring

/-- Some members come as close to `flatBest` as one likes. -/
lemma reach_flat (h : ∀ w ∈ ws, w.Legal) (hne : ws ≠ []) (hd : 0 < failW ws) {eta : ℝ} (heta : 0 < eta) :
    ∃ a b, 0 < a ∧ flatBest ws - eta < allAdd ws a b := by
  have hT := timeW_pos h hne
  have hH : 0 < failW ws / timeW ws := by positivity
  obtain ⟨h1, h2, h3⟩ := lowW_sum hH h
  have e0 : failW ws * log (failW ws / timeW ws) - failW ws / timeW ws * timeW ws = flatBest ws := by unfold flatBest; field_simp
  have h4 := h2.continuousAt.tendsto
  rw [h3, e0] at h4
  have h5 := (h4.mono_left nhdsWithin_le_nhds).eventually (lt_mem_nhds (show flatBest ws - eta < flatBest ws by linarith)) (l₁ := 𝓝[>] 0)
  obtain ⟨e, ⟨k1, k2⟩, k3⟩ := ((h1.and h5).and self_mem_nhdsWithin).exists
  exact ⟨√e, _, sqrt_pos.mpr k3, k2.trans_le k1⟩

/-- And if the failures are on average later than the middle of the time watched, some members are above it. -/
lemma above_flat (h : ∀ w ∈ ws, w.Legal) (hne : ws ≠ []) (hd : 0 < failW ws) (hm : timeV ws / timeW ws < failY ws / failW ws) :
    ∃ a b, 0 < a ∧ flatBest ws < allAdd ws a b := by
  have hT := timeW_pos h hne
  have hH : 0 < failW ws / timeW ws := by positivity
  obtain ⟨h1, h2, h3⟩ := lowW_sum hH h
  have e0 : failW ws * log (failW ws / timeW ws) - failW ws / timeW ws * timeW ws = flatBest ws := by unfold flatBest; field_simp
  rw [e0] at h3
  have hs : 0 < failY ws / (failW ws / timeW ws) + failW ws / (failW ws / timeW ws) ^ 2 - timeV ws - timeW ws / (failW ws / timeW ws) := by
    have e : failY ws / (failW ws / timeW ws) + failW ws / (failW ws / timeW ws) ^ 2 - timeV ws - timeW ws / (failW ws / timeW ws) =
        timeW ws * (failY ws / failW ws - timeV ws / timeW ws) := by field_simp; ring
    rw [e]; exact mul_pos hT (sub_pos.mpr hm)
  have h4 := (h2.tendsto_slope_zero_right).eventually (lt_mem_nhds hs)
  obtain ⟨e, ⟨k1, k2⟩, k3⟩ := ((h1.and h4).and self_mem_nhdsWithin).exists
  have k3 : 0 < e := k3
  refine ⟨√e, _, sqrt_pos.mpr k3, lt_of_lt_of_le ?_ k1⟩
  rw [zero_add, h3, smul_eq_mul] at k2
  have := (mul_pos_iff_of_pos_left (inv_pos.mpr k3)).mp k2
  linarith

/-! ## Nothing high is far out -/

lemma watch_one {F G : Watch → ℝ} {l : List Watch} (h : ∀ x ∈ l, F x ≤ G x) {w : Watch} (hw : w ∈ l) {A : ℝ} (hA : F w ≤ G w + A) :
    (l.map F).sum ≤ (l.map G).sum + A := by
  induction l with
  | nil => exact absurd hw List.not_mem_nil
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hw with rfl | hw
    · linarith [List.sum_le_sum fun y hy => h y (List.mem_cons_of_mem _ hy)]
    · linarith [ih (fun y hy => h y (List.mem_cons_of_mem _ hy)) hw, h x List.mem_cons_self]

lemma hazN_le_line {z : ℝ} (hz : 0 ≤ z) : hazN z ≤ hazN 0 + z := by linarith [hazN_lip hz]

/-- Far below its mean the hazard of a normal law is next to none. -/
lemma log_hazN_low {z : ℝ} (hz : z ≤ 0) : log (hazN z) ≤ -(z ^ 2) / 2 - log (tailN 0) := by
  have h1 : tailN 0 ≤ tailN z := by unfold tailN; linarith [area_strictMono.monotone hz]
  unfold hazN
  rw [log_div (bell_pos z).ne' (tailN_pos z).ne']
  have h2 := log_le_log (tailN_pos 0) h1
  have h3 : log (bell z) = -z ^ 2 / 2 := by unfold bell; rw [log_exp]
  linarith

/-- For `a` from 1 on a unit adds at most a number and `f log a`. -/
lemma Watch.adds_le {w : Watch} (h : w.Legal) : ∃ C, ∀ a b, 1 ≤ a → w.adds a b ≤ w.f * log a + C := by
  obtain ⟨n, f, u, y⟩ := w
  obtain ⟨hn, hf, huy⟩ := h
  simp only at hn hf huy
  have h0 := hazN_pos 0
  set t := min (y - u) 1 with ht
  have ht0 : 0 < t := lt_min (sub_pos.mpr huy) one_pos
  refine ⟨n * (|t * hazN 0 + t ^ 2 - 1 - log t| + |log (hazN 0)|), fun a b ha => ?_⟩
  have ha0 : 0 < a := by linarith
  unfold Watch.adds
  simp only
  have gap0 : 0 ≤ cumN (a * y + b) - cumN (a * u + b) :=
    sub_nonneg.mpr (cumN_mono.monotone (by linarith [mul_le_mul_of_nonneg_left huy.le ha0.le]))
  rcases hf with rfl | rfl
  · have : 0 ≤ n * (|t * hazN 0 + t ^ 2 - 1 - log t| + |log (hazN 0)|) := by positivity
    nlinarith [mul_nonneg hn.le gap0]
  · set z := a * y + b with hz
    have key : log (hazN z) - (cumN z - cumN (a * u + b)) ≤ |t * hazN 0 + t ^ 2 - 1 - log t| + |log (hazN 0)| := by
      rcases le_total z 0 with hz0 | hz0
      · have := log_le_log (hazN_pos z) (hazN_mono.monotone hz0)
        linarith [le_abs_self (log (hazN 0)), abs_nonneg (t * hazN 0 + t ^ 2 - 1 - log t)]
      · -- the last part of the watch, of the length `t` in `z`
        have k1 : cumN (a * u + b) ≤ cumN (z - t) := cumN_mono.monotone (by
          have : t ≤ a * (y - u) := (min_le_left _ _).trans (by nlinarith [sub_pos.mpr huy])
          rw [hz]; linarith)
        have k2 := (cumN_gap (show z - t < z by linarith) (z - t)).le
        have k3 : (z - t) * t ≤ hazN (z - t) * t := mul_le_mul_of_nonneg_right (lt_hazN _).le ht0.le
        have k4 : 0 ≤ hazN (z - t) * (hazN (z - t) - (z - t)) * ((z - (z - t)) ^ 2 - (z - t - (z - t)) ^ 2) / 2 := by
          have := (hazN_slope (z - t)).1
          rw [show (z - (z - t)) ^ 2 - (z - t - (z - t)) ^ 2 = t ^ 2 by ring]; positivity
        have k5 := log_le_log (hazN_pos z) (hazN_le_line hz0)
        have k6 := log_le_sub_one_of_pos (mul_pos ht0 (show 0 < hazN 0 + z by linarith))
        rw [log_mul ht0.ne' (by linarith)] at k6
        have k7 := le_abs_self (t * hazN 0 + t ^ 2 - 1 - log t)
        have k8 := abs_nonneg (log (hazN 0))
        have k9 : hazN (z - t) * (z - (z - t)) = hazN (z - t) * t := by ring
        rw [k9] at k2
        nlinarith
    have := mul_le_mul_of_nonneg_left key hn.le
    linarith

/-- A failure long before the mean of a narrow law. -/
lemma Watch.adds_before {w : Watch} (h : w.Legal) (hf : w.f = w.n) {a b g : ℝ} (ha : 0 < a) (hg : 0 < g) (hz : a * w.y + b ≤ -(a * g)) :
    w.adds a b ≤ w.f * log a + w.n * (|log (tailN 0)| - (a * g) ^ 2 / 2) := by
  obtain ⟨hn, -, huy⟩ := h
  have hz0 : a * w.y + b ≤ 0 := hz.trans (by have := mul_pos ha hg; linarith)
  have k1 := log_hazN_low hz0
  have k2 : (a * g) ^ 2 ≤ (a * w.y + b) ^ 2 := by
    have := pow_le_pow_left₀ (mul_pos ha hg).le (show a * g ≤ -(a * w.y + b) by linarith) 2
    rwa [neg_sq] at this
  have gap0 : 0 ≤ cumN (a * w.y + b) - cumN (a * w.u + b) :=
    sub_nonneg.mpr (cumN_mono.monotone (by linarith [mul_le_mul_of_nonneg_left huy.le ha.le]))
  unfold Watch.adds
  rw [hf]
  have k3 : log (hazN (a * w.y + b)) ≤ |log (tailN 0)| - (a * g) ^ 2 / 2 := by linarith [neg_abs_le (log (tailN 0))]
  nlinarith [mul_le_mul_of_nonneg_left k3 hn.le, mul_nonneg hn.le gap0]

/-- A unit still under watch long after it. -/
lemma Watch.adds_after {w : Watch} (h : w.Legal) {a b c : ℝ} (ha : 0 < a) (hc : w.u ≤ c) (hz : 0 ≤ a * c + b)
    (hbig : 4 ≤ a * (w.y - c)) : w.adds a b ≤ w.f * log a + w.n * (hazN 0 - (a * (w.y - c)) ^ 2 / 4) := by
  obtain ⟨hn, hf, huy⟩ := h
  have h0 := hazN_pos 0
  set g := a * (w.y - c) with hg
  set z := a * w.y + b with hzdef
  have ezc : a * c + b = z - g := by rw [hg, hzdef]; ring
  have hzg : g ≤ z := by linarith
  have k1 : cumN (a * w.u + b) ≤ cumN (z - g) := cumN_mono.monotone (by rw [← ezc]; linarith [mul_le_mul_of_nonneg_left hc ha.le])
  -- the hazard is above its place
  have k2 : (z ^ 2 - (z - g) ^ 2) / 2 ≤ cumN z - cumN (z - g) := by
    have mono : Monotone fun t => cumN t - t ^ 2 / 2 := monotone_of_deriv_nonneg
      (fun t => ((hasDeriv_cumN t).sub ((hasDerivAt_pow 2 t).div_const 2)).differentiableAt) fun t => by
        have : deriv (fun t => cumN t - t ^ 2 / 2) t = hazN t - ((2:ℕ) : ℝ) * t ^ (2 - 1) / 2 :=
          ((hasDeriv_cumN t).sub ((hasDerivAt_pow 2 t).div_const 2)).deriv
        show 0 ≤ deriv (fun t => cumN t - t ^ 2 / 2) t
        rw [this]; push_cast; simp only [pow_one]; linarith [lt_hazN t]
    have := mono (show z - g ≤ z by linarith)
    simp only at this; linarith
  have k3 : g * z / 2 ≤ (z ^ 2 - (z - g) ^ 2) / 2 := by nlinarith
  have hz0 : 0 ≤ z := by linarith
  have gap : g * z / 2 ≤ cumN z - cumN (a * w.u + b) := by linarith
  have gz : g ^ 2 ≤ g * z := by nlinarith
  unfold Watch.adds
  rcases hf with hf | hf
  · rw [hf]
    have : hazN 0 - g ^ 2 / 4 ≥ -(cumN z - cumN (a * w.u + b)) := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left this hn.le]
  · rw [hf]
    have k5 := log_le_log (hazN_pos z) (hazN_le_line hz0)
    have k6 := log_le_sub_one_of_pos (show 0 < hazN 0 + z by linarith)
    have : log (hazN z) - (cumN z - cumN (a * w.u + b)) ≤ hazN 0 - g ^ 2 / 4 := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left this hn.le]

/-- A failure at an age at which another unit had yet to be watched further: no narrow law is likely. -/
lemma not_narrow (h : ∀ w ∈ ws, w.Legal) (hp : ∃ w0 ∈ ws, w0.f = w0.n ∧ ∃ w1 ∈ ws, w0.y < w1.y) (K : ℝ) :
    ∃ A, 1 ≤ A ∧ ∀ a b, A ≤ a → allAdd ws a b < K := by
  obtain ⟨w0, hw0, hf0, w1, hw1, hlt⟩ := hp
  have L0 := h w0 hw0
  have L1 := h w1 hw1
  have hD := failW_nonneg h
  -- one number for all units
  have all : ∃ C : Watch → ℝ, ∀ w ∈ ws, ∀ a b, 1 ≤ a → w.adds a b ≤ w.f * log a + C w := by
    have : ∀ w : Watch, ∃ C, w ∈ ws → ∀ a b, 1 ≤ a → w.adds a b ≤ w.f * log a + C := fun w => by
      by_cases hw : w ∈ ws
      · obtain ⟨C, hC⟩ := Watch.adds_le (h w hw); exact ⟨C, fun _ => hC⟩
      · exact ⟨0, fun h => absurd h hw⟩
    choose C hC using this
    exact ⟨C, hC⟩
  obtain ⟨C, hC⟩ := all
  set c := (max w1.u w0.y + w1.y) / 2 with hc
  have m1 : max w1.u w0.y < w1.y := max_lt L1.2.2 hlt
  have c1 : w1.u ≤ c := by linarith [le_max_left w1.u w0.y]
  have c2 : c < w1.y := by linarith
  have c3 : w0.y < c := by linarith [le_max_right w1.u w0.y]
  set g := min (w1.y - c) (c - w0.y) with hg
  have hg0 : 0 < g := lt_min (by linarith) (by linarith)
  set k := min (w0.n * g ^ 2 / 2) (w1.n * g ^ 2 / 4) with hk
  have hk0 : 0 < k := lt_min (by have := L0.1; positivity) (by have := L1.1; positivity)
  set S := (ws.map C).sum
  set E := |w0.n * |log (tailN 0)| - C w0| + |w1.n * hazN 0 - C w1| with hE
  obtain ⟨B, -, hB⟩ := log_le_line hD (half_pos hk0)
  refine ⟨max (max 1 (4 / g)) (2 * (|B + S + E - K| + 1) / k), (le_max_left _ _).trans (le_max_left _ _), fun a b ha => ?_⟩
  have a1 : 1 ≤ a := ((le_max_left _ _).trans (le_max_left _ _)).trans ha
  have a2 : 4 ≤ a * g := by
    have := ((le_max_right 1 (4 / g)).trans (le_max_left _ _)).trans ha
    rwa [div_le_iff₀ hg0] at this
  have a3 := (le_max_right _ _).trans ha
  rw [div_le_iff₀ hk0] at a3
  have ha0 : 0 < a := by linarith
  have aa : a ≤ a ^ 2 := by nlinarith
  have key : allAdd ws a b ≤ (ws.map fun w => w.f * log a + C w).sum + (E - k * a ^ 2) := by
    rcases le_total (a * c + b) 0 with hz | hz
    · refine watch_one (fun w hw => hC w hw a b a1) hw0 ((Watch.adds_before L0 hf0 ha0 hg0 ?_).trans ?_)
      · have := mul_le_mul_of_nonneg_left (min_le_right (w1.y - c) (c - w0.y)) ha0.le
        rw [← hg] at this; linarith
      · have k1 := le_abs_self (w0.n * |log (tailN 0)| - C w0)
        have k2 := abs_nonneg (w1.n * hazN 0 - C w1)
        have k3 := mul_le_mul_of_nonneg_right (min_le_left (w0.n * g ^ 2 / 2) (w1.n * g ^ 2 / 4)) (sq_nonneg a)
        rw [← hk] at k3
        have k4 : w0.n * (|log (tailN 0)| - (a * g) ^ 2 / 2) = w0.n * |log (tailN 0)| - w0.n * g ^ 2 / 2 * a ^ 2 := by ring
        rw [k4]; linarith
    · have big : a * g ≤ a * (w1.y - c) := mul_le_mul_of_nonneg_left (min_le_left _ _) ha0.le
      refine watch_one (fun w hw => hC w hw a b a1) hw1 ((Watch.adds_after L1 ha0 c1 hz (a2.trans big)).trans ?_)
      have k1 := le_abs_self (w1.n * hazN 0 - C w1)
      have k2 := abs_nonneg (w0.n * |log (tailN 0)| - C w0)
      have k3 := mul_le_mul_of_nonneg_right (min_le_right (w0.n * g ^ 2 / 2) (w1.n * g ^ 2 / 4)) (sq_nonneg a)
      rw [← hk] at k3
      have k5 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) big 2) L1.1.le
      have k4 : w1.n * (a * g) ^ 2 = w1.n * g ^ 2 / 4 * a ^ 2 * 4 := by ring
      rw [k4] at k5
      linarith
  have e1 : (ws.map fun w => w.f * log a + C w).sum = failW ws * log a + S := by
    unfold failW
    rw [List.sum_map_add, List.sum_map_mul_right]
  rw [e1] at key
  have k1 := hB a ha0.le
  have k2 := le_abs_self (B + S + E - K)
  have k3 := mul_le_mul_of_nonneg_left aa hk0.le
  linarith

/-- **What is higher than `flatBest` is in a box**, if the failures are on average later than the middle of the time watched. -/
lemma in_box (h : ∀ w ∈ ws, w.Legal) (hne : ws ≠ []) (hd : 0 < failW ws) (hm : timeV ws / timeW ws < failY ws / failW ws)
    (hp : ∃ w0 ∈ ws, w0.f = w0.n ∧ ∃ w1 ∈ ws, w0.y < w1.y) {K : ℝ} (hK : flatBest ws < K) :
    ∃ a0 a1 R, 0 < a0 ∧ ∀ a b, 0 < a → K ≤ allAdd ws a b → a ∈ Icc a0 a1 ∧ b ∈ Icc (-R) R := by
  have hT := timeW_pos h hne
  set Y := failY ws / failW ws with hY
  set δ := Y - timeV ws / timeW ws with hδ
  have hδ0 : 0 < δ := sub_pos.mpr hm
  have near := fun {a : ℝ} (ha : 0 < a) (b : ℝ) => near_flat h hne hd hδ0 (by rw [hδ]; ring) ha b
  obtain ⟨a1, ha1, narrow⟩ := not_narrow h hp K
  set a0 := min 1 ((K - flatBest ws) / (timeW ws * δ)) with ha0
  have ha00 : 0 < a0 := lt_min one_pos (div_pos (sub_pos.mpr hK) (by positivity))
  obtain ⟨B, -, hB⟩ := log_le_line hd.le (half_pos hT)
  set X1 := 2 * (|B + timeW ws * (a1 ^ 2 * δ) - K| + 1) / timeW ws with hX1
  set Q := log a1 - K / failW ws with hQ
  set R0 := |Q - log (tailN 0)| * 2 + 1 + X1 / a0 with hR0
  have ha10 : 0 < a1 := by linarith
  have hX10 : 0 < X1 := by positivity
  have R00 : 0 < R0 := by positivity
  refine ⟨a0, a1, R0 + a1 * |Y|, ha00, fun a b ha hKa => ?_⟩
  have hX : 0 < a * hazN (a * Y + b) := mul_pos ha (hazN_pos _)
  have k1 := near ha b
  rw [← hY] at k1
  have up : a ≤ a1 := by
    by_contra hcon
    exact absurd hKa (not_le.mpr (narrow a b (not_le.mp hcon).le))
  have lowa : a0 ≤ a := by
    by_contra hcon
    have hlt := not_le.mp hcon
    have l1 := hlt.trans_le (min_le_left _ _)
    have l2 := hlt.trans_le (min_le_right _ _)
    rw [lt_div_iff₀ (by positivity)] at l2
    have k2 := log_line_le hd hT hX
    have k3 : a ^ 2 ≤ a := by nlinarith
    have k4 := mul_le_mul_of_nonneg_right k3 (show 0 ≤ timeW ws * δ by positivity)
    unfold flatBest at l2
    nlinarith
  -- the hazard at the mean of the failures is not great
  have hXle : a * hazN (a * Y + b) ≤ X1 := by
    have k2 := hB _ hX.le
    have k3 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ ha.le up 2) (show 0 ≤ timeW ws * δ by positivity)
    have k4 := le_abs_self (B + timeW ws * (a1 ^ 2 * δ) - K)
    rw [hX1, le_div_iff₀ hT]
    nlinarith
  have w1 : a * Y + b ≤ X1 / a0 := by
    rcases le_total (a * Y + b) 0 with hz | hz
    · exact hz.trans (by positivity)
    · rw [le_div_iff₀ ha00]
      have := lt_hazN (a * Y + b)
      nlinarith
  -- and not small
  have w2 : -(|Q - log (tailN 0)| * 2 + 1) ≤ a * Y + b := by
    by_contra hcon
    have hz := not_le.mp hcon
    have hz0 : a * Y + b ≤ 0 := by linarith [abs_nonneg (Q - log (tailN 0))]
    have k2 := (allAdd_le h ha b Y (timeV ws / timeW ws)).1
    rw [hY, div_mul_cancel₀ _ hd.ne', div_mul_cancel₀ _ hT.ne', sub_self, sub_self, mul_zero, mul_zero, add_zero, sub_zero, ← hY] at k2
    have k3 : 0 ≤ a * hazN (a * (timeV ws / timeW ws) + b) * timeW ws := by have := hazN_pos (a * (timeV ws / timeW ws) + b); positivity
    have k4 := log_hazN_low hz0
    have k5 := log_le_log ha up
    have k6 : K / failW ws ≤ log a + log (hazN (a * Y + b)) := by rw [div_le_iff₀ hd]; linarith
    have k7 := le_abs_self (Q - log (tailN 0))
    have k8 : (a * Y + b) ^ 2 / 2 ≤ Q - log (tailN 0) := by linarith
    nlinarith [abs_nonneg (Q - log (tailN 0))]
  have aY : |a * Y| ≤ a1 * |Y| := by rw [abs_mul, abs_of_pos ha]; exact mul_le_mul_of_nonneg_right up (abs_nonneg _)
  obtain ⟨y1, y2⟩ := abs_le.mp aY
  have p1 : 0 < X1 / a0 := by positivity
  have p2 : 0 ≤ |Q - log (tailN 0)| * 2 + 1 := by positivity
  exact ⟨⟨lowa, up⟩, by linarith, by linarith⟩

/-- **There is a best** of a continuous function that is below `allAdd`, and somewhere above `flatBest`. -/
lemma exists_best_normal (h : ∀ w ∈ ws, w.Legal) (hne : ws ≠ []) (hd : 0 < failW ws) (hm : timeV ws / timeW ws < failY ws / failW ws)
    (hp : ∃ w0 ∈ ws, w0.f = w0.n ∧ ∃ w1 ∈ ws, w0.y < w1.y) {ell : ℝ → ℝ → ℝ} (hc : ContinuousOn (fun q : ℝ × ℝ => ell q.1 q.2) (Ioi 0 ×ˢ univ))
    (hle : ∀ a b, 0 < a → ell a b ≤ allAdd ws a b) {as bs : ℝ} (has : 0 < as) (hbs : flatBest ws < ell as bs) :
    ∃ a b, 0 < a ∧ ∀ a' b', 0 < a' → ell a' b' ≤ ell a b := by
  obtain ⟨a0, a1, R, ha0, box⟩ := in_box h hne hd hm hp hbs
  have m0 := box as bs has (hle as bs has)
  obtain ⟨⟨a, b⟩, hq, hmax⟩ := (isCompact_Icc.prod isCompact_Icc).exists_isMaxOn (s := Icc a0 a1 ×ˢ Icc (-R) R) ⟨(as, bs), m0⟩
    (hc.mono fun q hq => ⟨ha0.trans_le hq.1.1, mem_univ _⟩)
  have top := isMaxOn_iff.mp hmax
  refine ⟨a, b, ha0.trans_le hq.1.1, fun a' b' ha' => ?_⟩
  by_cases hlt : ell as bs ≤ ell a' b'
  · exact top (a', b') (box a' b' ha' (hlt.trans (hle a' b' ha')))
  · exact (not_le.mp hlt).le.trans (top (as, bs) m0)

end Bounds

/-! ## Rows of ages -/

/-- The log-likelihood of a LogNormal whose log has the mean `mu` and the spread `sigma`. -/
noncomputable def logNormalLik (rows : List Row) (mu sigma : ℝ) : ℝ := (rows.map fun row => row.onLog.logLik mu sigma - row.logAge).sum

/-- It is that of the regression (`lognormalLik`) without covariates. -/
lemma logNormalLik_eq (rows : List Row) (mu sigma : ℝ) :
    logNormalLik rows mu sigma = lognormalLik (p := 0) (rows.map fun row => ⟨row, ![]⟩) sigma (mu, ![]) := by
  unfold logNormalLik lognormalLik
  rw [List.map_map]
  refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
  simp

/-- `(mu, sigma)` is a *best answer*: no LogNormal is higher. -/
def IsLogNormalBest (rows : List Row) (mu sigma : ℝ) : Prop :=
  0 < sigma ∧ ∀ m s, 0 < s → logNormalLik rows m s ≤ logNormalLik rows mu sigma

/-- The cumulative hazard at the age `x`, but for a constant. -/
noncomputable def cumAge (a b x : ℝ) : ℝ := if x ≤ 0 then -log allArea else cumN (a * log x + b)

/-- What a row adds, but for a number that no parameter is in. -/
noncomputable def Row.normVal (row : Row) (a b : ℝ) : ℝ :=
  row.failed * (log a + log (hazN (a * log row.last + b))) - row.n * (cumAge a b row.last - cumAge a b row.l)

noncomputable def normVals (rows : List Row) (a b : ℝ) : ℝ := (rows.map fun row => row.normVal a b).sum

lemma log_above {mu sigma x : ℝ} : log (normalChance mu sigma (logEnd x) ⊤) = -cumAge (1 / sigma) (-mu / sigma) x - log allArea := by
  have hA := allArea_pos
  unfold normalChance cumAge logEnd
  split_ifs with hx
  · simp [hA.ne']
  · have e : (log x - mu) / sigma = 1 / sigma * log x + -mu / sigma := by ring
    simp only [std_top, areaE_top, std_coe, areaE_coe]
    rw [e]
    show log (tailN _ / allArea) = _
    rw [log_div (tailN_pos _).ne' hA.ne']; unfold cumN; ring

lemma Row.normVal_eq {row : Row} (h : row.Legal) (hf : row.Followed) {mu sigma : ℝ} (hs : 0 < sigma) :
    row.onLog.logLik mu sigma = row.normVal (1 / sigma) (-mu / sigma) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hr, x, hx⟩ := hf
  have hr : r = ⊤ := hr
  subst hr
  obtain ⟨hn, hl, h⟩ := h
  have hA := allArea_pos
  rcases hx with hx | hx
  · have hx : seen = .failedAt x := hx
    subst hx
    have hx0 : 0 < x := lt_of_le_of_lt hl h.1
    show n * (log (normalDens mu sigma (log x)) - log (normalChance mu sigma (logEnd l) ⊤)) =
      n * (log (1 / sigma) + log (hazN (1 / sigma * log x + -mu / sigma))) - n * (cumAge (1 / sigma) (-mu / sigma) x - cumAge (1 / sigma) (-mu / sigma) l)
    rw [log_above]
    have e : (log x - mu) / sigma = 1 / sigma * log x + -mu / sigma := by ring
    have e2 : cumAge (1 / sigma) (-mu / sigma) x = cumN (1 / sigma * log x + -mu / sigma) := by
      unfold cumAge; exact ite_eq_right (not_le.mpr hx0)
    rw [e2]
    unfold normalDens hazN cumN
    rw [e]
    set z := 1 / sigma * log x + -mu / sigma
    rw [log_div (bell_pos z).ne' (mul_pos hs hA).ne', log_mul hs.ne' hA.ne', log_div (bell_pos z).ne' (tailN_pos z).ne', one_div, log_inv]
    ring
  · have hx : seen = .running x := hx
    subst hx
    show n * (log (normalChance mu sigma (logEnd x) ⊤) - log (normalChance mu sigma (logEnd l) ⊤)) =
      0 * (log (1 / sigma) + log (hazN (1 / sigma * log x + -mu / sigma))) - n * (cumAge (1 / sigma) (-mu / sigma) x - cumAge (1 / sigma) (-mu / sigma) l)
    rw [log_above, log_above]; ring

section Rows

variable {rows : List Row}

lemma logNormalLik_vals (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed) {mu sigma : ℝ} (hs : 0 < sigma) :
    logNormalLik rows mu sigma = normVals rows (1 / sigma) (-mu / sigma) - (rows.map Row.logAge).sum := by
  unfold logNormalLik normVals
  induction rows with
  | nil => simp
  | cons row rows ih =>
    have k := ih (fun r hr => h r (List.mem_cons_of_mem _ hr)) fun r hr => hf r (List.mem_cons_of_mem _ hr)
    simp only [List.map_cons, List.sum_cons]
    rw [k, Row.normVal_eq (h row List.mem_cons_self) (hf row List.mem_cons_self) hs]; ring

/-- A best answer is a highest point of `normVals`. -/
lemma lognormal_best_vals (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed) :
    (∃ mu sigma, IsLogNormalBest rows mu sigma) ↔ ∃ a b, 0 < a ∧ ∀ a' b', 0 < a' → normVals rows a' b' ≤ normVals rows a b := by
  have back : ∀ a b : ℝ, 0 < a → normVals rows a b = logNormalLik rows (-b / a) (1 / a) + (rows.map Row.logAge).sum := fun a b ha => by
    rw [logNormalLik_vals h hf (by positivity : 0 < 1 / a), one_div_one_div]
    have : -(-b / a) / (1 / a) = b := by field_simp
    rw [this]; ring
  constructor
  · rintro ⟨mu, sigma, hs, hbest⟩
    refine ⟨1 / sigma, -mu / sigma, by positivity, fun a b ha => ?_⟩
    have k := hbest (-b / a) (1 / a) (by positivity)
    rw [logNormalLik_vals h hf hs] at k
    rw [back a b ha]; linarith
  · rintro ⟨a, b, ha, hbest⟩
    refine ⟨-b / a, 1 / a, by positivity, fun m s hs => ?_⟩
    have k := hbest (1 / s) (-m / s) (by positivity)
    rw [back a b ha] at k
    rw [logNormalLik_vals h hf hs]; linarith

/-- The units that were watched at all, on the log of the age; one that was watched from the start counts from `L`. -/
noncomputable def watches (L : ℝ) (rows : List Row) : List Watch := by
  classical exact (rows.filter fun row => row.Says).map fun row => ⟨row.n, row.failed, if row.l = 0 then L else log row.l, log row.last⟩

lemma mem_watches {L : ℝ} {w : Watch} : w ∈ watches L rows ↔
    ∃ row ∈ rows, row.Says ∧ w = ⟨row.n, row.failed, if row.l = 0 then L else log row.l, log row.last⟩ := by
  classical
  unfold watches
  simp only [List.mem_map, List.mem_filter, decide_eq_true_eq]
  constructor
  · rintro ⟨row, ⟨h1, h2⟩, rfl⟩; exact ⟨row, h1, h2, rfl⟩
  · rintro ⟨row, h1, h2, rfl⟩; exact ⟨row, ⟨h1, h2⟩, rfl⟩

/-- What a sum over the rows is, if a row that says nothing adds nothing. -/
lemma sum_watches (L : ℝ) (F : Watch → ℝ) (G : Row → ℝ) (h0 : ∀ row ∈ rows, ¬row.Says → G row = 0)
    (h1 : ∀ row ∈ rows, row.Says → F ⟨row.n, row.failed, if row.l = 0 then L else log row.l, log row.last⟩ = G row) :
    ((watches L rows).map F).sum = (rows.map G).sum := by
  classical
  induction rows with
  | nil => simp [watches]
  | cons row rows ih =>
    have k := ih (fun r hr => h0 r (List.mem_cons_of_mem _ hr)) fun r hr => h1 r (List.mem_cons_of_mem _ hr)
    unfold watches at k ⊢
    by_cases hs : row.Says
    · simp only [List.filter_cons, hs, decide_true, ite_true, List.map_cons, List.sum_cons, k, h1 row List.mem_cons_self hs]
    · simp only [List.filter_cons, hs, decide_false, List.map_cons, List.sum_cons, h0 row List.mem_cons_self hs, zero_add]
      simpa using k

lemma sum_watches_le (L : ℝ) (F : Watch → ℝ) (G : Row → ℝ) (h0 : ∀ row ∈ rows, ¬row.Says → G row = 0)
    (h1 : ∀ row ∈ rows, row.Says → G row ≤ F ⟨row.n, row.failed, if row.l = 0 then L else log row.l, log row.last⟩) :
    (rows.map G).sum ≤ ((watches L rows).map F).sum := by
  classical
  induction rows with
  | nil => simp [watches]
  | cons row rows ih =>
    have k := ih (fun r hr => h0 r (List.mem_cons_of_mem _ hr)) fun r hr => h1 r (List.mem_cons_of_mem _ hr)
    unfold watches at k ⊢
    by_cases hs : row.Says
    · simp only [List.filter_cons, hs, decide_true, ite_true, List.map_cons, List.sum_cons]
      linarith [h1 row List.mem_cons_self hs]
    · simp only [List.filter_cons, hs, decide_false, List.map_cons, List.sum_cons, h0 row List.mem_cons_self hs, zero_add]
      simpa using k

variable (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed)

include h hf

lemma silent_row {row : Row} (hr : row ∈ rows) (hs : ¬row.Says) : row.failed = 0 ∧ row.last = row.l := by
  obtain ⟨-, hl, hle, hs', hf0, hfs⟩ := Row.ages (h row hr) (hf row hr)
  refine ⟨?_, le_antisymm (not_lt.mp fun hlt => hs (hs'.mpr hlt)) hle⟩
  by_contra hne
  exact hs (hfs (lt_of_le_of_ne hf0 (Ne.symm hne)))

/-- What the rows add is at most what the watches do, and the same if every unit came late. -/
lemma normVals_le (L : ℝ) : (∀ a b, normVals rows a b ≤ allAdd (watches L rows) a b) ∧
    (AllLate rows → ∀ a b, normVals rows a b = allAdd (watches L rows) a b) := by
  have zero : ∀ a b, ∀ row ∈ rows, ¬row.Says → row.normVal a b = 0 := fun a b row hr hs => by
    obtain ⟨e1, e2⟩ := silent_row h hf hr hs
    unfold Row.normVal; rw [e1, e2]; ring
  have last : ∀ row ∈ rows, row.Says → 0 < row.last := fun row hr hs => by
    obtain ⟨-, hl, -, hs', -⟩ := Row.ages (h row hr) (hf row hr)
    exact lt_of_le_of_lt hl (hs'.mp hs)
  constructor
  · intro a b
    refine sum_watches_le L _ _ (zero a b) fun row hr hs => ?_
    have hn := (h row hr).1
    unfold Row.normVal Watch.adds cumAge
    simp only [ite_eq_right (not_le.mpr (last row hr hs))]
    have : -log allArea ≤ cumN (a * (if row.l = 0 then L else log row.l) + b) := cumN_ge _
    by_cases hl : row.l = 0
    · simp only [hl, le_refl, ite_true] at this ⊢
      nlinarith
    · have hl' : ¬row.l ≤ 0 := not_le.mpr (lt_of_le_of_ne (h row hr).2.1 (Ne.symm hl))
      simp only [hl, hl', ite_false]; exact le_rfl
  · intro hlate a b
    refine (sum_watches L _ _ (zero a b) fun row hr hs => ?_).symm
    have hl := hlate row hr hs
    unfold Row.normVal Watch.adds cumAge
    simp only [ite_eq_right (not_le.mpr (last row hr hs)), ite_eq_right (not_le.mpr hl), ite_eq_right hl.ne']

lemma watches_legal {L : ℝ} (hL : ∀ row ∈ rows, row.Says → row.l = 0 → L < log row.last) : ∀ w ∈ watches L rows, w.Legal := by
  intro w hw
  obtain ⟨row, hr, hs, rfl⟩ := mem_watches.mp hw
  obtain ⟨hn, hl, -, hs', hf0, -⟩ := Row.ages (h row hr) (hf row hr)
  refine ⟨hn, ?_, ?_⟩
  · unfold Row.failed; split; exacts [Or.inr rfl, Or.inl rfl]
  · show (if row.l = 0 then L else log row.l) < log row.last
    split_ifs with h0
    · exact hL row hr hs h0
    · exact log_lt_log (lt_of_le_of_ne hl (Ne.symm h0)) (hs'.mp hs)

lemma watches_fail (L : ℝ) : failW (watches L rows) = failedWeight rows ∧
    failY (watches L rows) = (rows.map fun row => row.failed * log row.last).sum :=
  ⟨sum_watches L _ _ (fun row hr hs => (silent_row h hf hr hs).1) fun _ _ _ => rfl,
    sum_watches L _ _ (fun row hr hs => by rw [(silent_row h hf hr hs).1, zero_mul]) fun _ _ _ => rfl⟩

lemma watches_late (L : ℝ) (hlate : AllLate rows) : timeW (watches L rows) = timeWatched rows ∧
    timeV (watches L rows) = (rows.map fun row => row.n * ((log row.last ^ 2 - log row.l ^ 2) / 2)).sum := by
  constructor
  · refine sum_watches L _ _ (fun row hr hs => by rw [(silent_row h hf hr hs).2]; ring) fun row hr hs => ?_
    simp only [ite_eq_right (hlate row hr hs).ne']
  · refine sum_watches L _ _ (fun row hr hs => by rw [(silent_row h hf hr hs).2]; ring) fun row hr hs => ?_
    simp only [ite_eq_right (hlate row hr hs).ne']

omit hf in
/-- How the two sums grow with `L`, if some unit was watched from the start. -/
lemma watches_start (hs : SomeFromStart rows) : ∃ A B C, 0 < B ∧ ∀ L, timeW (watches L rows) = A - B * L ∧ timeV (watches L rows) = C - B * L ^ 2 / 2 := by
  classical
  have gen : ∃ A B C, 0 ≤ B ∧ (SomeFromStart rows → 0 < B) ∧ ∀ L, timeW (watches L rows) = A - B * L ∧ timeV (watches L rows) = C - B * L ^ 2 / 2 := by
    clear hs
    have hn : ∀ row ∈ rows, 0 < row.n := fun row hr => (h row hr).1
    clear h
    induction rows with
    | nil => exact ⟨0, 0, 0, le_rfl, by rintro ⟨r, hr, -⟩; exact absurd hr List.not_mem_nil, fun L => by simp [watches, timeW, timeV]⟩
    | cons row rows ih =>
      obtain ⟨A, B, C, hB, hB', k⟩ := ih fun r hr => hn r (List.mem_cons_of_mem _ hr)
      have hn0 := hn row List.mem_cons_self
      have expand : ∀ L, watches L (row :: rows) = if row.Says then ⟨row.n, row.failed, if row.l = 0 then L else log row.l, log row.last⟩ :: watches L rows
          else watches L rows := fun L => by
        unfold watches
        by_cases hs : row.Says <;> simp [hs]
      by_cases hs : row.Says
      · by_cases hl : row.l = 0
        · refine ⟨A + row.n * log row.last, B + row.n, C + row.n * (log row.last ^ 2 / 2), by positivity, fun _ => by positivity, fun L => ?_⟩
          obtain ⟨k1, k2⟩ := k L
          rw [expand, ite_eq_left hs]
          simp only [timeW, timeV, hl, ite_true, List.map_cons, List.sum_cons] at k1 k2 ⊢
          rw [k1, k2]; constructor <;> ring
        · refine ⟨A + row.n * (log row.last - log row.l), B, C + row.n * ((log row.last ^ 2 - log row.l ^ 2) / 2), hB, ?_, fun L => ?_⟩
          · rintro ⟨r, hr, h1, h2⟩
            rcases List.mem_cons.mp hr with rfl | hr
            · exact absurd h2 hl
            · exact hB' ⟨r, hr, h1, h2⟩
          · obtain ⟨k1, k2⟩ := k L
            rw [expand, ite_eq_left hs]
            simp only [timeW, timeV, hl, ite_false, List.map_cons, List.sum_cons] at k1 k2 ⊢
            rw [k1, k2]; constructor <;> ring
      · refine ⟨A, B, C, hB, ?_, fun L => by rw [expand, ite_eq_right hs]; exact k L⟩
        rintro ⟨r, hr, h1, h2⟩
        rcases List.mem_cons.mp hr with rfl | hr
        · exact absurd h1 hs
        · exact hB' ⟨r, hr, h1, h2⟩
  obtain ⟨A, B, C, -, hB, k⟩ := gen
  exact ⟨A, B, C, hB hs, k⟩

omit h hf in
lemma continuousOn_normVals : ContinuousOn (fun q : ℝ × ℝ => normVals rows q.1 q.2) (Ioi 0 ×ˢ univ) := by
  have cum : ∀ x : ℝ, Continuous fun q : ℝ × ℝ => cumAge q.1 q.2 x := fun x => by
    unfold cumAge
    split_ifs
    · exact continuous_const
    · exact continuous_cumN.comp (by fun_prop)
  have one : ∀ row : Row, ContinuousOn (fun q : ℝ × ℝ => row.normVal q.1 q.2) (Ioi 0 ×ˢ univ) := fun row => by
    have h1 : ContinuousOn (fun q : ℝ × ℝ => log q.1) (Ioi 0 ×ˢ univ) := continuousOn_fst.log fun q hq => (show (0:ℝ) < q.1 from hq.1).ne'
    have h2 : Continuous fun q : ℝ × ℝ => log (hazN (q.1 * log row.last + q.2)) :=
      (continuous_hazN.comp (by fun_prop)).log fun q => (hazN_pos _).ne'
    exact (continuousOn_const.mul (h1.add h2.continuousOn)).sub
      (continuousOn_const.mul ((cum row.last).sub (cum row.l)).continuousOn)
  unfold normVals
  induction rows with
  | nil => simpa using continuousOn_const
  | cons row rows ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (one row).add ih

/-- If one age explains every row and some unit failed, there is no best answer. -/
lemma none_if_age_explains (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (he : OneAgeExplains rows) :
    ¬∃ a b, 0 < a ∧ ∀ a' b', 0 < a' → normVals rows a' b' ≤ normVals rows a b := by
  rintro ⟨a0, b0, -, hbest⟩
  obtain ⟨t, ht, he⟩ := he
  have hD := failedWeight_pos h hf hd
  have low : ∃ C, ∀ a, 0 < a → failedWeight rows * log a - C ≤ normVals rows a (-(a * log t)) := by
    clear hbest hd hD
    unfold failedWeight normVals
    induction rows with
    | nil => exact ⟨0, fun a _ => by simp⟩
    | cons row rows ih =>
      obtain ⟨C, hC⟩ := ih (fun r hr => h r (List.mem_cons_of_mem _ hr)) (fun r hr => hf r (List.mem_cons_of_mem _ hr))
        fun r hr => he r (List.mem_cons_of_mem _ hr)
      have hn := (h row List.mem_cons_self).1
      have h0 : 0 ≤ cumN 0 + log allArea := by linarith [cumN_ge 0]
      have low0 : ∀ a b x, -log allArea ≤ cumAge a b x := fun a b x => by unfold cumAge; split_ifs; exacts [le_rfl, cumN_ge _]
      have key : ∃ C, ∀ a, 0 < a → row.failed * log a - C ≤ row.normVal a (-(a * log t)) := by
        obtain ⟨hr, x, hx | hx⟩ := hf row List.mem_cons_self
        · have hxt : x = t := by
            have := he row List.mem_cons_self
            simp only [Row.ExplainedBy, hx, hr] at this
            exact le_antisymm this.1 (this.2 (WithTop.coe_lt_top x))
          have hf1 : row.failed = row.n := by simp [Row.failed, hx]
          have hl1 : row.last = t := by simp [Row.last, hx, hxt]
          refine ⟨row.n * (cumN 0 + log allArea - log (hazN 0)), fun a ha => ?_⟩
          have e1 : cumAge a (-(a * log t)) t = cumN 0 := by
            unfold cumAge; rw [ite_eq_right (not_le.mpr ht)]; congr 1; ring
          unfold Row.normVal
          rw [hf1, hl1, e1, show a * log t + -(a * log t) = 0 by ring]
          nlinarith [mul_le_mul_of_nonneg_left (low0 a (-(a * log t)) row.l) hn.le]
        · have hf1 : row.failed = 0 := by simp [Row.failed, hx]
          have hl1 : row.last = x := by simp [Row.last, hx]
          refine ⟨row.n * (cumN 0 + log allArea), fun a ha => ?_⟩
          have hleg := (h row List.mem_cons_self).2.2
          simp only [hx] at hleg
          unfold Row.normVal
          rw [hf1, hl1]
          rcases hleg.1.eq_or_lt with hl | hl
          · rw [hl]; nlinarith [mul_nonneg hn.le h0]
          · have hxt : x ≤ t := by
              have := he row List.mem_cons_self
              simp only [Row.ExplainedBy, hx] at this
              exact this hl
            have hx0 : 0 < x := lt_of_le_of_lt (h row List.mem_cons_self).2.1 hl
            have e1 : cumAge a (-(a * log t)) x ≤ cumN 0 := by
              unfold cumAge; rw [ite_eq_right (not_le.mpr hx0)]
              exact cumN_mono.monotone (by linarith [mul_le_mul_of_nonneg_left (log_le_log hx0 hxt) ha.le])
            nlinarith [mul_le_mul_of_nonneg_left e1 hn.le, mul_le_mul_of_nonneg_left (low0 a (-(a * log t)) row.l) hn.le]
      obtain ⟨C', hC'⟩ := key
      refine ⟨C + C', fun a ha => ?_⟩
      have k1 := hC a ha
      have k2 := hC' a ha
      simp only [List.map_cons, List.sum_cons]; linarith
  obtain ⟨C, hC⟩ := low
  set V := normVals rows a0 b0
  have k1 := hC (exp ((V + C + 1) / failedWeight rows)) (exp_pos _)
  rw [log_exp, mul_div_cancel₀ _ hD.ne'] at k1
  linarith [hbest (exp ((V + C + 1) / failedWeight rows)) (-(exp ((V + C + 1) / failedWeight rows) * log t)) (exp_pos _)]

variable (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)

include hd

/-- No one age explains every row: a unit failed at an age at which another had yet to be watched further. -/
lemma watches_pair (hn : ¬OneAgeExplains rows) (L : ℝ) :
    ∃ w0 ∈ watches L rows, w0.f = w0.n ∧ ∃ w1 ∈ watches L rows, w0.y < w1.y := by
  have hD := failedWeight_pos h hf hd
  obtain ⟨r1, hr1, hs1, hlt⟩ := watched_later h hf hd hn
  -- a failure that is not later than their mean
  obtain ⟨r0, hr0, hf0, hle⟩ : ∃ r0 ∈ rows, 0 < r0.failed ∧ log r0.last ≤ meanLogAge rows := by
    by_contra hcon
    push Not at hcon
    obtain ⟨r, hr, x, hx⟩ := hd
    have k : (rows.map fun row => row.failed * meanLogAge rows).sum < (rows.map fun row => row.failed * log row.last).sum := by
      refine List.sum_lt_sum _ _ (fun row hrow => ?_) ⟨r, hr, ?_⟩
      · rcases (Row.ages (h row hrow) (hf row hrow)).2.2.2.2.1.eq_or_lt with h0 | h0
        · rw [← h0]; simp
        · exact mul_le_mul_of_nonneg_left (hcon row hrow h0).le h0.le
      · have h0 : 0 < r.failed := by simp only [Row.failed, hx]; exact (h r hr).1
        exact mul_lt_mul_of_pos_left (hcon r hr h0) h0
    rw [List.sum_map_mul_right] at k
    have e : failedWeight rows * meanLogAge rows = (rows.map fun row => row.failed * log row.last).sum := by unfold meanLogAge; field_simp
    unfold failedWeight at e
    linarith
  have hs0 := (Row.ages (h r0 hr0) (hf r0 hr0)).2.2.2.2.2 hf0
  refine ⟨_, mem_watches.mpr ⟨r0, hr0, hs0, rfl⟩, ?_, _, mem_watches.mpr ⟨r1, hr1, hs1, rfl⟩, hle.trans_lt hlt⟩
  show r0.failed = r0.n
  unfold Row.failed at hf0 ⊢
  split at hf0
  · rfl
  · exact absurd hf0 (lt_irrefl _)

lemma watches_ne (L : ℝ) : watches L rows ≠ [] := by
  obtain ⟨r, hr, hs⟩ := one_says h hf hd
  exact List.ne_nil_of_mem (mem_watches.mpr ⟨r, hr, hs.2, rfl⟩)

/-- **A LogNormal, and every unit came late** (Theorem 7). There is a best answer exactly if the mean log age of the failures is later than the middle of
the time watched, and no one age explains every row. -/
theorem lognormal_best_iff_late (hlate : AllLate rows) :
    (∃ mu sigma, IsLogNormalBest rows mu sigma) ↔ middleWatched rows < meanLogAge rows ∧ ¬OneAgeExplains rows := by
  rw [lognormal_best_vals h hf]
  have hD := failedWeight_pos h hf hd
  have L0 := watches_legal h hf (L := 0) fun row hr hs h0 => absurd h0 (hlate row hr hs).ne'
  have ne := watches_ne h hf hd 0
  obtain ⟨e1, e2⟩ := watches_fail h hf 0
  obtain ⟨e3, e4⟩ := watches_late h hf 0 hlate
  have eq := (normVals_le h hf 0).2 hlate
  have e5 : failY (watches 0 rows) / failW (watches 0 rows) = meanLogAge rows := by rw [e1, e2]; rfl
  have e6 : timeV (watches 0 rows) / timeW (watches 0 rows) = middleWatched rows := by rw [e3, e4]; rfl
  have hd' : 0 < failW (watches 0 rows) := e1 ▸ hD
  constructor
  · intro hbest
    refine ⟨?_, fun he => none_if_age_explains h hf hd he hbest⟩
    by_contra hcon
    obtain ⟨a, b, ha, hmax⟩ := hbest
    have k1 := not_above_flat L0 ne hd' (by rw [e5, e6]; exact not_lt.mp hcon) ha b
    obtain ⟨a', b', ha', k2⟩ := reach_flat L0 ne hd' (sub_pos.mpr k1)
    have k3 := hmax a' b' ha'
    rw [eq, eq] at k3
    linarith
  · rintro ⟨hm, hn⟩
    have hm' : timeV (watches 0 rows) / timeW (watches 0 rows) < failY (watches 0 rows) / failW (watches 0 rows) := by rw [e5, e6]; exact hm
    obtain ⟨a, b, ha, k⟩ := above_flat L0 ne hd' hm'
    exact exists_best_normal L0 ne hd' hm' (watches_pair h hf hd hn 0) continuousOn_normVals (fun a b _ => (eq a b).le) ha (by rw [eq]; exact k)

/-- **A LogNormal, and some unit was watched from the start** (Corollary 2, for these rows). There is a best answer exactly if no one age explains every row. -/
theorem lognormal_best_iff_from_start (hs : SomeFromStart rows) :
    (∃ mu sigma, IsLogNormalBest rows mu sigma) ↔ ¬OneAgeExplains rows := by
  rw [lognormal_best_vals h hf]
  have hD := failedWeight_pos h hf hd
  refine ⟨fun hbest he => none_if_age_explains h hf hd he hbest, fun hn => ?_⟩
  obtain ⟨A, B, C, hB, sums⟩ := watches_start h hs
  set K := normVals rows 1 0
  set Y := meanLogAge rows
  set D := failedWeight rows
  -- a start of the watch that is early enough
  have t1 : Tendsto (fun L : ℝ => A - B * L) atBot atTop := by
    have : Tendsto (fun L : ℝ => -B * L) atBot atTop := tendsto_id.const_mul_atBot_of_neg (neg_neg_of_pos hB)
    exact (tendsto_atTop_add_const_left _ A this).congr fun L => by ring
  have t2 : Tendsto (fun L : ℝ => C - B * L ^ 2 / 2 - Y * (A - B * L)) atBot atBot := by
    have k1 : Tendsto (fun L : ℝ => B * Y - B / 2 * L) atBot atTop := by
      have : Tendsto (fun L : ℝ => -(B / 2) * L) atBot atTop := tendsto_id.const_mul_atBot_of_neg (by linarith)
      exact (tendsto_atTop_add_const_left _ (B * Y) this).congr fun L => by ring
    exact (tendsto_atBot_add_const_left _ (C - Y * A) (tendsto_id.atBot_mul_atTop₀ k1)).congr fun L => by simp only [id]; ring
  have t3 : ∀ᶠ L in atBot, ∀ row ∈ rows, row.Says → row.l = 0 → L < log row.last := by
    clear hn hs sums t1 t2 hD hd h hf K Y D
    induction rows with
    | nil => exact Eventually.of_forall fun L row hr => absurd hr List.not_mem_nil
    | cons r rs ih =>
      filter_upwards [ih, eventually_lt_atBot (log r.last)] with L k1 k2 row hr
      rcases List.mem_cons.mp hr with rfl | hr
      · exact fun _ _ => k2
      · exact k1 row hr
  obtain ⟨L, hL, k1, k2⟩ := (t3.and ((t1.eventually_gt_atTop (max 0 (exp ((D * log D - D - K) / D)))).and (t2.eventually_lt_atBot 0))).exists
  have legal := watches_legal h hf hL
  have ne := watches_ne h hf hd L
  obtain ⟨e1, e2⟩ := watches_fail h hf L
  obtain ⟨e3, e4⟩ := sums L
  have hT : 0 < timeW (watches L rows) := timeW_pos legal ne
  have e5 : failY (watches L rows) / failW (watches L rows) = Y := by rw [e1, e2]; rfl
  have hd' : 0 < failW (watches L rows) := e1 ▸ hD
  have hm : timeV (watches L rows) / timeW (watches L rows) < failY (watches L rows) / failW (watches L rows) := by
    rw [e5, div_lt_iff₀ hT, e3, e4]; linarith
  have hflat : flatBest (watches L rows) < K := by
    have k3 := (le_max_right _ _).trans_lt k1
    rw [← e3] at k3
    have k4 := log_lt_log (exp_pos _) k3
    rw [log_exp, div_lt_iff₀ hD] at k4
    unfold flatBest
    rw [e1, log_div hD.ne' hT.ne']
    show D * (log D - _) - D < K
    linarith
  exact exists_best_normal legal ne hd' hm (watches_pair h hf hd hn L) continuousOn_normVals (fun a b _ => (normVals_le h hf L).1 a b) one_pos hflat

end Rows

end Surpyval

#print axioms Surpyval.not_above_flat
#print axioms Surpyval.above_flat
#print axioms Surpyval.reach_flat
#print axioms Surpyval.exists_best_normal
#print axioms Surpyval.lognormal_best_iff_late
#print axioms Surpyval.lognormal_best_iff_from_start
