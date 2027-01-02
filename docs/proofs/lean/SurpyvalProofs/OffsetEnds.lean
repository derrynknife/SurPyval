import SurpyvalProofs.OffsetChartRows
import SurpyvalProofs.OffsetAnyShape

/-!
# The offsets next to the first known failure

The data are any number of units, each with a count, that were watched from the start (no late entry) and whose window has no end: failures at a known age, units still running at
an age, units found failed by an age, and units known to have failed between two ages. `x1` is the first age at which, or by which, a unit is known to have failed (`OffsetData`).
The model is a Weibull with an offset before `x1`. At each such offset there is a best scale and shape (`IsBestAt`; `offset_best_each` says when), and `offsetProfile rows x1 s`
is the likelihood with these at the offset `x1 - 1 / s`, so `s` goes to infinity as the offset comes near `x1`. Shown is that this likelihood goes one way from a given offset all
the way to `x1`, from numbers that are worked out from the data.

* **Theorem 10a (a)**, `rises_next_to_failure`: where the best shape is at most `B < 1` at the offsets from `x1 - V` on, and `V B S < n1 (1 - B) - m B`, it rises all the way.
  `n1` is the count of the failures at `x1`, `m` that of the units found failed by `x1` and of the ranges that end there, and `S` the sum of `n / (q - x1)` over the units found
  failed by a later age `q` and the ranges up to a later age that start before `x1`.
* **Theorem 10a (b)**, `best_shape_below`: the best shape at an offset is below `B` if, at the shape `B`, the slope of the log-likelihood in `a = - shape * log scale` is above 0
  at a number `a1` and below 0 at a larger one `a2`, and the slope in the shape is below 0 for every `a` between them.
* The two together, `rises_to_first_failure`: with these three signs at every offset from `x1 - e^(-Q)` on (`ShapesBelow`).
* **Theorem 10b**, `falls_next_to_first`: where no unit is known to have failed at `x1` itself, only by `x1` or later, and the best shape is at most `B` at the offsets from
  `x1 - e^(-Q)` on, it falls all the way if `K - B Λ - Q e^(-Q) J > 0`. `K`, `Λ` and `J` are `fallK`, `fallLambda` and `fallJ`; they are made of the ages, the counts, `B`, `Q`,
  the most `Y` that the log of a later age is, the least time `least` to one, and a bound `h` on the hazard summed up to a later age, which comes from the units that were seen
  running. The ages can be in any unit.
* With `ShapesBelow` for the bound on the shape: `falls_to_first_found`.
* The unit of the ages can be any: `unit_last` carries a result for the last stretch from one unit to another, and `unit_peaks` says that the number of peaks is the same.

The profile's own derivative is not used. For 10a the best scale and shape at the one offset are held, and the likelihood is compared with that at an offset nearer to `x1`. For
10b they are held too, and the slope of the likelihood in the offset there is below 0; as the profile is continuous (`profile_moves`) it falls.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The profile, by its best points -/

section Profile

variable {rows : List OffsetRow} {x1 : ℝ}

lemma profile_is_best {s alpha beta : ℝ} (hs : 0 < s) (h : IsBestAt rows (x1 - 1 / s) alpha beta) :
    offsetProfile rows x1 s = offsetLogLik rows (x1 - 1 / s) alpha beta := by
  unfold offsetProfile
  rw [ite_eq_left hs]
  refine le_antisymm (csSup_le ⟨_, alpha, beta, h.1, h.2.1, rfl⟩ ?_) (le_csSup ⟨offsetLogLik rows (x1 - 1 / s) alpha beta, ?_⟩ ⟨alpha, beta, h.1, h.2.1, rfl⟩)
  · rintro y ⟨a, b, ha, hb, rfl⟩; exact h.2.2 a b ha hb
  · rintro y ⟨a, b, ha, hb, rfl⟩; exact h.2.2 a b ha hb

lemma le_profile (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta) {s a b : ℝ} (hs : 0 < s) (ha : 0 < a) (hb : 0 < b) :
    offsetLogLik rows (x1 - 1 / s) a b ≤ offsetProfile rows x1 s := by
  obtain ⟨a', b', h⟩ := best (x1 - 1 / s) (by have := one_div_pos.mpr hs; linarith)
  rw [profile_is_best hs h]; exact h.2.2 a b ha hb

end Profile

/-! ## Next to an exact first failure: the rows -/

/-- `log (1 - e^(-u))` rises by at most as much as `log u`. -/
lemma chance_less_than_log {u v : ℝ} (hu : 0 < u) (huv : u ≤ v) : log (1 - exp (-v)) - log (1 - exp (-u)) ≤ log v - log u := by
  have hv : 0 < v := hu.trans_le huv
  have pos : ∀ {w : ℝ}, 0 < w → 0 < 1 - exp (-w) := fun {w} hw => by
    have : exp (-w) < 1 := by rw [exp_lt_one_iff]; linarith
    linarith
  rw [← log_div (pos hv).ne' (pos hu).ne', ← log_div hv.ne' hu.ne']
  refine log_le_log (div_pos (pos hv) (pos hu)) ?_
  rw [div_le_div_iff₀ (pos hu) hu]
  -- a concave function that is 0 at 0
  have k := convexOn_exp.2 (mem_univ 0) (mem_univ (-v)) (sub_nonneg.mpr ((div_le_one hv).mpr huv)) (by positivity : 0 ≤ u / v) (by ring)
  simp only [smul_eq_mul, mul_zero, zero_add, exp_zero, mul_one] at k
  rw [show u / v * -v = -u by field_simp] at k
  have k2 := mul_le_mul_of_nonneg_left k hv.le
  have e : v * (1 - u / v + u / v * exp (-v)) = v - u * (1 - exp (-v)) := by field_simp; ring
  rw [e] at k2
  linarith

/-- For a shape of 1 at most the chance to live to an age is convex in it, so a range of a given width has less of a chance the later it is. -/
lemma later_range {alpha beta u v h : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hb1 : beta ≤ 1) (hu : 0 ≤ u) (huv : u ≤ v) (hh : 0 ≤ h) :
    surv alpha beta (u + h) - surv alpha beta (v + h) ≤ surv alpha beta u - surv alpha beta v := by
  have c1 : ConvexOn ℝ (Ici (0:ℝ)) fun x => (-(x / alpha) ^ beta) := by
    have k := (Real.concaveOn_rpow hb.le hb1).comp_linearMap (LinearMap.mulRight ℝ alpha⁻¹)
    have k2 : ConcaveOn ℝ (Ici (0:ℝ)) fun x => (x / alpha) ^ beta := by
      refine (k.subset (fun x hx => ?_) (convex_Ici 0)).congr fun x _ => ?_
      · exact mul_nonneg hx (inv_nonneg.mpr ha.le)
      · simp [div_eq_mul_inv]
    exact k2.neg
  have c2 : ConvexOn ℝ (Ici (0:ℝ)) fun x => surv alpha beta x := ⟨convex_Ici 0, fun x hx y hy a b ha hb hab =>
    (exp_le_exp.mpr (c1.2 hx hy ha hb hab)).trans (convexOn_exp.2 (mem_univ _) (mem_univ _) ha hb hab)⟩
  · rcases (add_nonneg (sub_nonneg.mpr huv) hh).eq_or_lt with h0 | h0
    · have : u = v := by linarith
      rw [this]; simp
    · -- `u + h` and `v` are between `u` and `v + h`
      have m1 : u ∈ Ici (0:ℝ) := hu
      have m2 : v + h ∈ Ici (0:ℝ) := by have : 0 ≤ v + h := by linarith
                                        exact this
      have q1 : 0 ≤ h / (v - u + h) := div_nonneg hh h0.le
      have q2 : 0 ≤ (v - u) / (v - u + h) := div_nonneg (by linarith) h0.le
      have q : (v - u) / (v - u + h) + h / (v - u + h) = 1 := by field_simp
      have k1 := c2.2 m1 m2 q2 q1 q
      have k2 := c2.2 m1 m2 q1 q2 (by linarith)
      simp only [smul_eq_mul] at k1 k2
      rw [show (v - u) / (v - u + h) * u + h / (v - u + h) * (v + h) = u + h by field_simp; ring] at k1
      rw [show h / (v - u + h) * u + (v - u) / (v - u + h) * (v + h) = v by field_simp; ring] at k2
      have k3 : surv alpha beta (u + h) + surv alpha beta v ≤ ((v - u) / (v - u + h) + h / (v - u + h)) * (surv alpha beta u + surv alpha beta (v + h)) := by linarith
      rw [q, one_mul] at k3; linarith

/-! ## What a row adds as the offset moves away from `x1` -/

/-- The failures at `x1`: `n1` on the page. -/
noncomputable def OffsetRow.exactFirst (x1 : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => if x = x1 then row.n else 0
  | _ => 0

/-- The units found failed by `x1`, and the ranges that end there: `m` on the page. -/
noncomputable def OffsetRow.foundFirst (x1 : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedBy x => if x = x1 then row.n else 0
  | .failedBetween _ b => if b = x1 then row.n else 0
  | _ => 0

/-- What is summed up in Theorem 10a: `n / (q - x1)` for the units found failed by a later age `q`, and the ranges up to such an age that start before `x1`. -/
noncomputable def OffsetRow.foundLater (x1 : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedBy x => if x = x1 then 0 else row.n / (x - x1)
  | .failedBetween a b => if a < x1 ∧ b ≠ x1 then row.n / (b - x1) else 0
  | _ => 0

lemma log_rise {d v w : ℝ} (hd : 0 < d) (hv : 0 < v) (hvw : v < w) : log (d + w) - log (d + v) ≤ (w - v) / d := by
  rw [← log_div (by linarith) (by linarith)]
  have k := log_le_sub_one_of_pos (div_pos (by linarith : 0 < d + w) (by linarith : 0 < d + v))
  refine k.trans ?_
  rw [div_sub_one (by linarith), div_le_div_iff₀ (by linarith) hd]
  nlinarith

/-- What a row can add at most as the offset moves away, from `v` to `w` before `x1`, with the scale and a shape of 1 at most held. -/
lemma away_row {row : OffsetRow} {x1 : ℝ} (h : row.Legal) (hl : row.l = ⊥) (h1 : (x1 : WithTop ℝ) ≤ row.knownBy) {v w alpha beta : ℝ} (hv : 0 < v) (hvw : v < w)
    (ha : 0 < alpha) (hb : 0 < beta) (hb1 : beta ≤ 1) :
    row.value (fun t => hazAt t (x1 - w) alpha beta) (since (offsetCum (x1 - w) alpha beta) row.l) ≤
      row.value (fun t => hazAt t (x1 - v) alpha beta) (since (offsetCum (x1 - v) alpha beta) row.l) +
        (row.foundFirst x1 * (beta * (log w - log v)) - row.exactFirst x1 * ((1 - beta) * (log w - log v)) + row.foundLater x1 * (beta * (w - v))) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := hl
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  have hlog : 0 < log w - log v := sub_pos.mpr (log_lt_log hv hvw)
  have cum : ∀ t, offsetCum (x1 - v) alpha beta t ≤ offsetCum (x1 - w) alpha beta t := fun t => by
    unfold offsetCum
    have := le_max_right (t - (x1 - v)) 0
    have : max (t - (x1 - v)) 0 ≤ max (t - (x1 - w)) 0 := max_le_max (by linarith) le_rfl
    gcongr
  have cpos : ∀ {t u : ℝ}, 0 < u → x1 ≤ t → 0 < offsetCum (x1 - u) alpha beta t := fun {t u} hu ht => offsetCum_pos (by linarith) ha hb
  have clog : ∀ {t u : ℝ}, 0 < u → x1 ≤ t → log (offsetCum (x1 - u) alpha beta t) = beta * (log (t - x1 + u) - log alpha) := fun {t u} hu ht => by
    unfold offsetCum
    rw [max_eq_left (by linarith), log_rpow (by apply div_pos _ ha; linarith), log_div (by linarith) ha.ne']; ring_nf
  -- a unit found failed by `x`
  have found : ∀ x, x1 ≤ x → log (1 - exp (-offsetCum (x1 - w) alpha beta x)) ≤ log (1 - exp (-offsetCum (x1 - v) alpha beta x)) +
      (if x = x1 then beta * (log w - log v) else beta * (w - v) / (x - x1)) := fun x hx => by
    have k := chance_less_than_log (cpos hv hx) (cum x)
    rw [clog hv hx, clog (hv.trans hvw) hx] at k
    split_ifs with e
    · rw [e, sub_self, zero_add, zero_add] at k; rw [e]; linarith
    · have hx' : 0 < x - x1 := sub_pos.mpr (lt_of_le_of_ne hx (Ne.symm e))
      have k2 := mul_le_mul_of_nonneg_left (log_rise hx' hv hvw) hb.le
      rw [mul_div_assoc]; linarith
  simp only [OffsetRow.value, OffsetRow.exactFirst, OffsetRow.foundFirst, OffsetRow.foundLater, since, entryHaz, sub_zero]
  cases seen with
  | failedAt x =>
    have hx : x1 ≤ x := WithTop.coe_le_coe.mp h1
    simp only [zero_mul, zero_sub, add_zero]
    have hz : ∀ u, 0 < u → hazAt x (x1 - u) alpha beta = log (beta / alpha) + (beta - 1) * (log (x - x1 + u) - log alpha) := fun u hu => by
      unfold hazAt
      have : 0 < (x - (x1 - u)) / alpha := div_pos (by linarith) ha
      rw [log_mul (by positivity) (by positivity), log_rpow this, log_div (by linarith : 0 < x - (x1 - u)).ne' ha.ne', show x - (x1 - u) = x - x1 + u by ring]
    rw [hz _ hv, hz _ (hv.trans hvw)]
    have k := cum x
    split_ifs with e
    · rw [e, sub_self, zero_add, zero_add]; rw [e] at k
      have := mul_le_mul_of_nonneg_left k hn.le
      linarith
    · have k2 : log (x - x1 + v) ≤ log (x - x1 + w) := log_le_log (by linarith) (by linarith)
      have k3 := mul_le_mul_of_nonneg_left k2 (sub_nonneg.mpr hb1)
      have := mul_le_mul_of_nonneg_left (add_le_add k3 k) hn.le
      linarith
  | running x =>
    simp only [zero_mul, zero_sub, neg_zero, add_zero]
    exact mul_le_mul_of_nonneg_left (neg_le_neg (cum x)) hn.le
  | failedBy x =>
    have hx : x1 ≤ x := WithTop.coe_le_coe.mp h1
    have k := mul_le_mul_of_nonneg_left (found x hx) hn.le
    simp only [zero_mul, sub_zero]
    refine k.trans (le_of_eq ?_)
    split_ifs with e
    · ring
    · ring
  | failedBetween a b =>
    have hb' : x1 ≤ b := WithTop.coe_le_coe.mp h1
    have hab : a < b := h.2.1
    simp only [zero_mul, sub_zero]
    have pos : ∀ u, 0 < u → 0 < exp (-offsetCum (x1 - u) alpha beta a) - exp (-offsetCum (x1 - u) alpha beta b) := fun u hu =>
      sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg (offsetCum_lt ha hb hab (by linarith))))
    have e1 : ∀ u, exp (-offsetCum (x1 - u) alpha beta a) ≤ 1 := fun u => by
      rw [exp_le_one_iff]; linarith [offsetCum_nonneg (gamma := x1 - u) (beta := beta) ha a]
    by_cases hp : x1 - v ≤ a
    · -- neither offset is past its start
      have k : exp (-offsetCum (x1 - w) alpha beta a) - exp (-offsetCum (x1 - w) alpha beta b) ≤
          exp (-offsetCum (x1 - v) alpha beta a) - exp (-offsetCum (x1 - v) alpha beta b) := by
        have := later_range (h := w - v) ha hb hb1 (by linarith : 0 ≤ a - (x1 - v)) (by linarith : a - (x1 - v) ≤ b - (x1 - v)) (by linarith)
        unfold surv at this; unfold offsetCum
        rw [max_eq_left (by linarith), max_eq_left (by linarith), max_eq_left (by linarith), max_eq_left (by linarith)]
        rw [show a - (x1 - v) + (w - v) = a - (x1 - w) by ring, show b - (x1 - v) + (w - v) = b - (x1 - w) by ring] at this
        exact this
      have k2 := mul_le_mul_of_nonneg_left (log_le_log (pos w (hv.trans hvw)) k) hn.le
      have k3 : 0 ≤ (if b = x1 then n else 0) * (beta * (log w - log v)) := by split_ifs <;> positivity
      have k4 : 0 ≤ (if a < x1 ∧ b ≠ x1 then n / (b - x1) else 0) * (beta * (w - v)) := by
        have : 0 < w - v := by linarith
        split_ifs with c
        · have : 0 < b - x1 := sub_pos.mpr (lt_of_le_of_ne hb' (Ne.symm c.2))
          positivity
        · simp
      linarith
    · -- the offset is past its start in the end
      have hp := not_le.mp hp
      have e0 : offsetCum (x1 - v) alpha beta a = 0 := offsetCum_before hb hp.le
      have k := mul_le_mul_of_nonneg_left ((log_le_log (pos w (hv.trans hvw)) (sub_le_sub_right (e1 w) _)).trans (found b hb')) hn.le
      rw [e0, neg_zero, exp_zero]
      refine k.trans (le_of_eq ?_)
      by_cases c : b = x1
      · rw [ite_eq_left c, ite_eq_left c, ite_eq_right (by tauto)]; ring
      · rw [ite_eq_right c, ite_eq_right c, ite_eq_left ⟨by linarith, c⟩]; ring

/-- **Next to an exact first failure the likelihood rises (Theorem 10a (a)).** -/
theorem rises_next_to_failure {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥)
    (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta) {V B : ℝ} (hV : 0 < V)
    (shape : ∀ gamma alpha beta, x1 - V ≤ gamma → gamma < x1 → IsBestAt rows gamma alpha beta → beta ≤ B) (hB : B < 1)
    (enough : V * (B * (rows.map (OffsetRow.foundLater x1)).sum) < (rows.map (OffsetRow.exactFirst x1)).sum * (1 - B) - (rows.map (OffsetRow.foundFirst x1)).sum * B) :
    StrictMonoOn (offsetProfile rows x1) (Ici (1 / V)) := by
  intro s hs s' hs' hss
  have hs : 1 / V ≤ s := hs
  have s0 : 0 < s := (one_div_pos.mpr hV).trans_le hs
  have s0' : 0 < s' := s0.trans hss
  set w := 1 / s with hw
  set v := 1 / s' with hv
  have v0 : 0 < v := one_div_pos.mpr s0'
  have hvw : v < w := one_div_lt_one_div_of_lt s0 hss
  have hwV : w ≤ V := by rw [hw, one_div_le s0 hV]; exact hs
  obtain ⟨alpha, beta, h⟩ := best (x1 - w) (by linarith)
  have hbB := shape _ _ _ (by linarith) (by linarith) h
  have ha := h.1
  have hb := h.2.1
  rw [profile_is_best s0 h]
  refine lt_of_lt_of_le ?_ (le_profile best s0' ha hb)
  rw [← hv, ← hw, offset_sum H (by linarith) ha hb, offset_sum H (by linarith) ha hb]
  have k := List.sum_le_sum fun row hrow => away_row (H.legal row hrow) (hl row hrow) (H.first row hrow) v0 hvw ha hb (hbB.trans hB.le)
  refine k.trans_lt ?_
  rw [List.sum_map_add, List.sum_map_add, sum_minus, List.sum_map_mul_right, List.sum_map_mul_right, List.sum_map_mul_right]
  set n1 := (rows.map (OffsetRow.exactFirst x1)).sum with hn1
  set m := (rows.map (OffsetRow.foundFirst x1)).sum with hm
  set S := (rows.map (OffsetRow.foundLater x1)).sum with hS
  have pos : ∀ (f : OffsetRow → ℝ), (∀ row ∈ rows, 0 ≤ f row) → 0 ≤ (rows.map f).sum := fun f hf =>
    List.sum_nonneg fun y hy => by obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy; exact hf row hrow
  have n0 : 0 ≤ n1 := pos _ fun row hrow => by
    have := (H.legal row hrow).1.le
    unfold OffsetRow.exactFirst; split
    · split_ifs <;> simp [this]
    · exact le_rfl
  have m0 : 0 ≤ m := pos _ fun row hrow => by
    have := (H.legal row hrow).1.le
    unfold OffsetRow.foundFirst; split
    · split_ifs <;> simp [this]
    · split_ifs <;> simp [this]
    · exact le_rfl
  have S0 : 0 ≤ S := pos _ fun row hrow => by
    have h1 := (H.legal row hrow).1.le
    have h2 := H.first row hrow
    unfold OffsetRow.foundLater; unfold OffsetRow.knownBy at h2; split <;> simp_all
    · split_ifs
      · exact le_rfl
      · exact div_nonneg h1 (by linarith)
    · split_ifs
      · exact div_nonneg h1 (by linarith)
      · exact le_rfl
  -- `log w - log v` is more than `(w - v) / V`
  have k1 : (w - v) ≤ V * (log w - log v) := by
    have k := log_le_sub_one_of_pos (div_pos v0 (v0.trans hvw))
    rw [log_div v0.ne' (v0.trans hvw).ne'] at k
    have k2 := mul_le_mul_of_nonneg_left k (v0.trans hvw).le
    have e : w * (v / w - 1) = v - w := by field_simp [(v0.trans hvw).ne']
    rw [e] at k2
    have : 0 < log w - log v := sub_pos.mpr (log_lt_log v0 hvw)
    nlinarith
  have hg : 0 < log w - log v := sub_pos.mpr (log_lt_log v0 hvw)
  have k2 : S * (beta * (w - v)) ≤ V * (B * S) * (log w - log v) := by
    calc S * (beta * (w - v)) ≤ S * (B * (V * (log w - log v))) := by
          have : 0 ≤ w - v := by linarith
          have := hb.le.trans hbB
          gcongr
      _ = _ := by ring
  have k3 : (n1 * (1 - B) - m * B) * (log w - log v) ≤ (n1 * (1 - beta) - m * beta) * (log w - log v) := by
    refine mul_le_mul_of_nonneg_right ?_ hg.le
    nlinarith
  have k4 := mul_lt_mul_of_pos_right enough hg
  linarith

/-! ## The slopes of a row -/

/-- The age is one of what is known of the row. -/
def OffsetRow.KnowsAge (t : ℝ) (row : OffsetRow) : Prop :=
  match row.seen with
  | .failedAt x => t = x
  | .running x => t = x
  | .failedBy x => t = x
  | .failedBetween a b => t = a ∨ t = b

/-- The slope of what a row from the start adds, where the hazard summed up to the age `t` is `D t` and changes by `D t * y t`, and the log hazard changes by `h t`. -/
noncomputable def OffsetRow.slope (h y D : ℝ → ℝ) (row : OffsetRow) : ℝ :=
  row.n * match row.seen with
    | .failedAt x => h x - D x * y x
    | .running x => -(D x * y x)
    | .failedBy x => D x * y x / (exp (D x) - 1)
    | .failedBetween a b => (D b * y b - D a * y a) / (exp (D b - D a) - 1) - D a * y a

lemma by_slope {D : ℝ → ℝ} {y r : ℝ} (hD : HasDerivAt D (D r * y) r) (p : 0 < D r) :
    HasDerivAt (fun r => log (1 - exp (-D r))) (D r * y / (exp (D r) - 1)) r := by
  have p1 : exp (-D r) < 1 := by rw [exp_lt_one_iff]; linarith
  have p2 : 1 < exp (D r) := by rw [one_lt_exp_iff]; exact p
  have p3 : exp (D r) - 1 ≠ 0 := by linarith
  have p4 : 1 - exp (-D r) ≠ 0 := by linarith
  have k1 : HasDerivAt (fun r => 1 - exp (-D r)) (-(exp (-D r) * -(D r * y))) r := (HasDerivAt.exp hD.neg).const_sub 1
  refine (k1.log p4).congr_deriv ?_
  have e : exp (-D r) * exp (D r) = 1 := by rw [← exp_add]; simp
  rw [div_eq_div_iff p4 p3]
  linear_combination (D r * y) * e

lemma between_slope {D E : ℝ → ℝ} {y z r : ℝ} (hD : HasDerivAt D (D r * y) r) (hE : HasDerivAt E (E r * z) r) (p : D r < E r) :
    HasDerivAt (fun r => log (exp (-D r) - exp (-E r))) ((E r * z - D r * y) / (exp (E r - D r) - 1) - D r * y) r := by
  have p1 : exp (-E r) < exp (-D r) := exp_lt_exp.mpr (by linarith)
  have p2 : 1 < exp (E r - D r) := by rw [one_lt_exp_iff]; linarith
  have p3 : exp (E r - D r) - 1 ≠ 0 := by linarith
  have p4 : exp (-D r) - exp (-E r) ≠ 0 := by linarith
  have k1 : HasDerivAt (fun r => exp (-D r) - exp (-E r)) (exp (-D r) * -(D r * y) - exp (-E r) * -(E r * z)) r := (HasDerivAt.exp hD.neg).sub (HasDerivAt.exp hE.neg)
  refine (k1.log p4).congr_deriv ?_
  have e : exp (-D r) = exp (-E r) * exp (E r - D r) := by rw [← exp_add]; ring_nf
  have p5 := exp_ne_zero (-E r)
  rw [e] at p4 ⊢
  generalize exp (E r - D r) = A at *
  generalize exp (-E r) = B at *
  have e2 : B * A - B = B * (A - 1) := by ring
  rw [e2]
  field_simp
  ring

lemma row_slope {row : OffsetRow} (hl : row.l = ⊥) {g D : ℝ → ℝ → ℝ} {h y : ℝ → ℝ} {r : ℝ} (hg : ∀ x, row.seen = .failedAt x → HasDerivAt (fun r => g r x) (h x) r)
    (hD : ∀ t, row.KnowsAge t → HasDerivAt (fun r => D r t) (D r t * y t) r)
    (h1 : ∀ x, row.seen = .failedBy x → 0 < D r x) (h2 : ∀ a b, row.seen = .failedBetween a b → D r a < D r b) :
    HasDerivAt (fun r => row.value (g r) (since (D r) row.l)) (row.slope h y (D r)) r := by
  obtain ⟨seen, l, e, n⟩ := row
  obtain rfl : l = ⊥ := hl
  simp only [OffsetRow.value, OffsetRow.slope, since, entryHaz, sub_zero]
  refine HasDerivAt.const_mul n ?_
  cases seen with
  | failedAt x => exact (hg x rfl).sub (hD x rfl)
  | running x => exact (hD x rfl).neg
  | failedBy x => exact by_slope (hD x rfl) (h1 x rfl)
  | failedBetween a b => exact between_slope (hD a (Or.inl rfl)) (hD b (Or.inr rfl)) (h2 a b rfl)

lemma slopes_add {ι : Type*} {l : List ι} {f : ι → ℝ → ℝ} {f' : ι → ℝ} {r : ℝ} (h : ∀ i ∈ l, HasDerivAt (f i) (f' i) r) :
    HasDerivAt (fun r => (l.map fun i => f i r).sum) (l.map f').sum r := by
  induction l with
  | nil => simpa using hasDerivAt_const r (0:ℝ)
  | cons i l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h i List.mem_cons_self).add (ih fun j hj => h j (List.mem_cons_of_mem _ hj))

/-! ## The slopes in the near chart -/

/-- The slope of the log-likelihood in `a`, in the near chart. -/
noncomputable def nearSlopeA (rows : List OffsetRow) (x1 q a b : ℝ) : ℝ :=
  (rows.map (OffsetRow.slope (fun _ => 1) (fun _ => 1) (nearCum x1 q a b))).sum

/-- And that in the shape `b`. -/
noncomputable def nearSlopeB (rows : List OffsetRow) (x1 q a b : ℝ) : ℝ :=
  (rows.map (OffsetRow.slope (fun t => 1 / b + nearAge q (t - x1)) (fun t => nearAge q (t - x1)) (nearCum x1 q a b))).sum

section Slopes

variable {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥)
include H hl

/-- The slope along any path of `(a, b)`, at a held offset. -/
lemma near_path {q : ℝ} {a b : ℝ → ℝ} {a' b' r : ℝ} (hb : 0 < b r) (ha' : HasDerivAt a a' r) (hb' : HasDerivAt b b' r) :
    HasDerivAt (fun r => nearLogLik rows x1 q (a r) (b r)) (a' * nearSlopeA rows x1 q (a r) (b r) + b' * nearSlopeB rows x1 q (a r) (b r)) r := by
  have k : ∀ row ∈ rows, HasDerivAt (fun r => row.value (nearHaz x1 q (a r) (b r)) (since (nearCum x1 q (a r) (b r)) row.l))
      (row.slope (fun t => a' + b' * (1 / b r + nearAge q (t - x1))) (fun t => a' + b' * nearAge q (t - x1)) (nearCum x1 q (a r) (b r))) r := fun row hrow => by
    have pos : ∀ t, x1 ≤ t → 0 < nearCum x1 q (a r) (b r) t := fun t ht => by
      unfold nearCum; rw [ite_eq_left (by linarith [exp_pos (-q)])]; exact exp_pos _
    have h1 := H.first row hrow
    have h2 := (H.legal row hrow).2
    refine row_slope (hl row hrow) (g := fun r => nearHaz x1 q (a r) (b r)) (D := fun r => nearCum x1 q (a r) (b r)) (fun x _ => ?_) (fun t _ => ?_) (fun x e => ?_) fun u v e => ?_
    · refine (((ha'.add (hb'.log hb.ne')).add (hb'.mul_const _)).sub_const _).congr_deriv ?_
      ring
    · unfold nearCum
      split_ifs with h
      · have k0 : HasDerivAt (fun r => a r + b r * nearAge q (t - x1)) (a' + b' * nearAge q (t - x1)) r := ha'.add (hb'.mul_const _)
        exact k0.exp
      · simpa using hasDerivAt_const r (0:ℝ)
    · unfold OffsetRow.knownBy at h1; rw [e] at h1
      exact pos x (WithTop.coe_le_coe.mp h1)
    · unfold OffsetRow.knownBy at h1; rw [e] at h1 h2
      show nearCum _ _ _ _ _ < nearCum _ _ _ _ _
      rw [nearCum_is hb, nearCum_is hb]
      exact offsetCum_lt (exp_pos _) hb h2.2.1 (by have : x1 ≤ v := WithTop.coe_le_coe.mp h1
                                                   linarith [exp_pos (-q)])
  refine (slopes_add k).congr_deriv ?_
  unfold nearSlopeA nearSlopeB
  rw [← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add]
  congr 1
  refine List.map_congr_left fun row _ => ?_
  obtain ⟨seen, l, e, n⟩ := row
  cases seen <;> simp only [OffsetRow.slope] <;> ring

/-- These are the slopes. -/
theorem near_slopes {q a b : ℝ} (hb : 0 < b) : HasDerivAt (fun a => nearLogLik rows x1 q a b) (nearSlopeA rows x1 q a b) a ∧
    HasDerivAt (fun b => nearLogLik rows x1 q a b) (nearSlopeB rows x1 q a b) b := by
  constructor
  · simpa using near_path H hl (q := q) (a := id) (b := fun _ => b) (r := a) hb (hasDerivAt_id a) (hasDerivAt_const a b)
  · simpa using near_path H hl (q := q) (a := fun _ => a) (b := id) (r := b) hb (hasDerivAt_const b a) (hasDerivAt_id b)

/-- **A bound on the best shape (Theorem 10a (b)).** At one offset, `x1 - e^(-q)`: at the shape `B` the slope of the log-likelihood in `a` is above 0 at `a1` and below 0 at `a2`,
and that in the shape is below 0 for every `a` from the one to the other. Then the best shape at that offset is below `B`. -/
theorem best_shape_below {q B a1 a2 : ℝ} (hB : 0 < B) (h12 : a1 < a2) (up : 0 < nearSlopeA rows x1 q a1 B) (down : nearSlopeA rows x1 q a2 B < 0)
    (less : ∀ a ∈ Icc a1 a2, nearSlopeB rows x1 q a B < 0) {alpha beta : ℝ} (h : IsBestAt rows (x1 - exp (-q)) alpha beta) : beta < B := by
  obtain ⟨ha, hb, best⟩ := h
  set a' := -(beta * log alpha) with ha'
  have best : ∀ a b, 0 < b → nearLogLik rows x1 q a b ≤ nearLogLik rows x1 q a' beta := fun a b hb' => by
    rw [near_is_offset H hb', ← offset_is_near H ha hb]; exact best _ _ (exp_pos _) hb'
  by_contra hc
  have hc : B ≤ beta := not_lt.mp hc
  -- the highest point on the stretch at `B`
  have cont : ContinuousOn (fun a => nearLogLik rows x1 q a B) (Icc a1 a2) := fun a _ => (near_slopes H hl hB).1.continuousAt.continuousWithinAt
  obtain ⟨a0, h0, top⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr h12.le) cont
  have n1 : a0 ≠ a1 := fun e => by
    have d := (near_slopes H hl (q := q) (a := a1) hB).1
    have ev := (hasDerivAt_iff_tendsto_slope.mp d).eventually_const_lt up
    have ev2 := (ev.filter_mono (nhdsWithin_mono _ (fun x (hx : a1 < x) => ne_of_gt hx) : 𝓝[>] a1 ≤ _)).and (Ioo_mem_nhdsGT h12)
    obtain ⟨x, hx, hx1, hx2⟩ := ev2.exists
    rw [slope_def_field, div_pos_iff_of_pos_right (by linarith)] at hx
    have := top (show x ∈ Icc a1 a2 from ⟨hx1.le, hx2.le⟩)
    rw [e] at this
    exact absurd (sub_pos.mp hx) (not_lt.mpr this)
  have n2 : a0 ≠ a2 := fun e => by
    have d := (near_slopes H hl (q := q) (a := a2) hB).1
    have ev := (hasDerivAt_iff_tendsto_slope.mp d).eventually_lt_const down
    have ev2 := (ev.filter_mono (nhdsWithin_mono _ (fun x (hx : x < a2) => ne_of_lt hx) : 𝓝[<] a2 ≤ _)).and (Ioo_mem_nhdsLT h12)
    obtain ⟨x, hx, hx1, hx2⟩ := ev2.exists
    rw [slope_def_field, div_lt_iff_of_neg (by linarith), zero_mul] at hx
    have := top (show x ∈ Icc a1 a2 from ⟨hx1.le, hx2.le⟩)
    rw [e] at this
    exact absurd (sub_pos.mp hx) (not_lt.mpr this)
  have i0 : a0 ∈ Ioo a1 a2 := ⟨lt_of_le_of_ne h0.1 n1.symm, lt_of_le_of_ne h0.2 n2⟩
  have flat : nearSlopeA rows x1 q a0 B = 0 := (top.isLocalMax (Icc_mem_nhds i0.1 i0.2)).hasDerivAt_eq_zero (near_slopes H hl hB).1
  -- a little lower in the shape it is higher
  have d := (near_slopes H hl (q := q) (a := a0) hB).2
  have neg := less a0 h0
  obtain ⟨x, hx, hx1, hx2⟩ : ∃ x, nearLogLik rows x1 q a0 B < nearLogLik rows x1 q a0 x ∧ 0 < x ∧ x < B := by
    have ev := (hasDerivAt_iff_tendsto_slope.mp d).eventually_lt_const neg
    have ev2 := (ev.filter_mono (nhdsWithin_mono _ (fun x (hx : x < B) => ne_of_lt hx) : 𝓝[<] B ≤ _)).and (Ioo_mem_nhdsLT hB)
    obtain ⟨x, hx, hx1, hx2⟩ := ev2.exists
    rw [slope_def_field, div_lt_iff_of_neg (by linarith), zero_mul] at hx
    exact ⟨x, sub_pos.mp hx, hx1, hx2⟩
  -- and the best is not higher than there, along the line from the one to the other
  have line : ConcaveOn ℝ (Icc (0:ℝ) 1) fun r => nearLogLik rows x1 q (a0 + r * (a' - a0)) (B + r * (beta - B)) := by
    refine ⟨convex_Icc 0 1, fun u hu v hv s t hs ht hst => ?_⟩
    have p : ∀ u ∈ Icc (0:ℝ) 1, 0 < B + u * (beta - B) := fun u hu => by have := mul_nonneg hu.1 (sub_nonneg.mpr hc); linarith
    have k := (near_concave H hl q).2 (x := (a0 + u * (a' - a0), B + u * (beta - B))) (p u hu) (y := (a0 + v * (a' - a0), B + v * (beta - B))) (p v hv) hs ht hst
    simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul] at k ⊢
    refine k.trans (le_of_eq ?_)
    obtain rfl : t = 1 - s := by linarith
    congr 1 <;> ring
  have dl : HasDerivAt (fun r => nearLogLik rows x1 q (a0 + r * (a' - a0)) (B + r * (beta - B))) ((beta - B) * nearSlopeB rows x1 q a0 B) 0 := by
    have k := near_path H hl (q := q) (a := fun r => a0 + r * (a' - a0)) (b := fun r => B + r * (beta - B)) (r := 0) (by simpa using hB)
      (((hasDerivAt_id (0:ℝ)).mul_const _).const_add _) (((hasDerivAt_id (0:ℝ)).mul_const _).const_add _)
    simpa [flat] using k
  have k := line.slope_le_of_hasDerivAt (x := 0) (y := 1) ⟨le_rfl, zero_le_one⟩ ⟨zero_le_one, le_rfl⟩ zero_lt_one dl
  rw [slope_def_field] at k
  simp only [zero_mul, one_mul, add_zero, sub_zero, div_one, add_sub_cancel] at k
  have k2 : (beta - B) * nearSlopeB rows x1 q a0 B ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hc) neg.le
  have k3 := best a0 x hx1
  linarith

end Slopes

/-! ## The profile is continuous -/

section Moves

variable {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥)
include H hl

/-- In the near chart there is one best point at most. -/
lemma near_strict (hd : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b) (q : ℝ) :
    StrictConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => nearLogLik rows x1 q p.1 p.2 := by
  have hg : x1 - exp (-q) < x1 := by have := exp_pos (-q); linarith
  have k := strict_no_windows (moved_rows H hg) (moved_start H hl _) (moved_ages H hd hg)
  have e : ∀ a b : ℝ, 0 < b → nearLogLik rows x1 q a b = logLik (rows.map (OffsetRow.less (x1 - exp (-q)))) (exp (-a / b)) b := fun a b hb => by
    rw [near_is_offset H hb, offsetLogLik_less hb (H.after hg), neg_div]
  refine ⟨fun p hp r hr a b ha hb hab => ?_, fun p hp r hr hne a b ha hb hab => ?_⟩
  · exact k.1 (x := (p.2, p.1)) hp (y := (r.2, r.1)) hr ha hb hab
  · have hp' : 0 < p.2 := hp
    have hr' : 0 < r.2 := hr
    have := k.2 (x := (p.2, p.1)) hp (y := (r.2, r.1)) hr (fun e => hne (Prod.ext (Prod.ext_iff.mp e).2 (Prod.ext_iff.mp e).1)) ha hb hab
    simp only [smul_eq_mul, Prod.smul_mk, Prod.mk_add_mk, Prod.snd_add, Prod.fst_add, Prod.smul_fst, Prod.smul_snd] at this ⊢
    rw [e _ _ hp', e _ _ hr', e _ _ (by positivity)]
    exact this

omit hl in
/-- The profile, over `q`, and its best points. -/
lemma near_best (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta) (q : ℝ) :
    ∃ p : ℝ × ℝ, 0 < p.2 ∧ (∀ a b, 0 < b → nearLogLik rows x1 q a b ≤ nearLogLik rows x1 q p.1 p.2) ∧ offsetProfile rows x1 (exp q) = nearLogLik rows x1 q p.1 p.2 ∧
      IsBestAt rows (x1 - exp (-q)) (exp (-(p.1 / p.2))) p.2 := by
  obtain ⟨alpha, beta, ha, hb, h⟩ := best (x1 - exp (-q)) (by have := exp_pos (-q); linarith)
  have h' : ∀ a b, 0 < b → nearLogLik rows x1 q a b ≤ nearLogLik rows x1 q (-(beta * log alpha)) beta := fun a b hb' => by
    rw [near_is_offset H hb', ← offset_is_near H ha hb]; exact h _ _ (exp_pos _) hb'
  refine ⟨(-(beta * log alpha), beta), hb, h', profile_at_best_near H hb h', exp_pos _, hb, fun a b ha' hb' => ?_⟩
  rw [← near_is_offset H hb, offset_is_near H ha' hb']; exact h' _ _ hb'

/-- **The profile is continuous**, as the best scale and shape move continuously with the offset. -/
theorem profile_moves (hd : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b)
    (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta) : Continuous fun q => offsetProfile rows x1 (exp q) := by
  choose t ht using near_best H best
  have oC : IsOpen {p : ℝ × ℝ | 0 < p.2} := isOpen_lt continuous_const continuous_snd
  have cont : ∀ p ∈ {p : ℝ × ℝ | 0 < p.2}, ∀ q ∈ (univ : Set ℝ), ContinuousAt (fun p : (ℝ × ℝ) × ℝ => nearLogLik rows x1 p.2 p.1.1 p.1.2) (p, q) := fun p hp q _ => by
    exact ContinuousAt.comp (g := fun p : ℝ × ℝ × ℝ => nearLogLik rows x1 p.1 p.2.1 p.2.2) (f := fun p : (ℝ × ℝ) × ℝ => (p.2, p.1.1, p.1.2))
      (near_continuous H (p := (q, p.1, p.2)) hp) (continuous_snd.prodMk ((continuous_fst.comp continuous_fst).prodMk (continuous_snd.comp continuous_fst))).continuousAt
  have ct : ContinuousOn t univ := by
    refine best_moves oC isOpen_univ (fun p q => nearLogLik rows x1 q p.1 p.2) (fun q _ => near_concave H hl q) cont t (fun q _ => (ht q).1) fun q _ p hp hne => ?_
    refine lt_of_le_of_ne ((ht q).2.1 p.1 p.2 hp) fun e => hne ?_
    refine (near_strict H hl hd q).eq_of_isMaxOn (fun r hr => ?_) (fun r hr => (ht q).2.1 r.1 r.2 hr) hp (ht q).1
    show nearLogLik rows x1 q r.1 r.2 ≤ nearLogLik rows x1 q p.1 p.2
    rw [e]; exact (ht q).2.1 r.1 r.2 hr
  rw [continuous_iff_continuousAt]
  intro q
  have e : (fun q => offsetProfile rows x1 (exp q)) = fun q => nearLogLik rows x1 q (t q).1 (t q).2 := funext fun q => (ht q).2.2.1
  rw [e]
  exact ContinuousAt.comp (g := fun p : (ℝ × ℝ) × ℝ => nearLogLik rows x1 p.2 p.1.1 p.1.2) (f := fun q => (t q, q)) (cont (t q) (ht q).1 q trivial)
    ((ct.continuousAt univ_mem).prodMk continuousAt_id)

end Moves

/-- A continuous function that is higher a little before each point after `Q` falls from `Q` on. -/
lemma falls_of_higher_before {P : ℝ → ℝ} (cont : Continuous P) {Q : ℝ} (h : ∀ q, Q < q → ∃ᶠ r in 𝓝[<] q, P q < P r) : StrictAntiOn P (Ici Q) := by
  intro q1 h1 q2 h2 h12
  have h1 : Q ≤ q1 := h1
  obtain ⟨m, hm, top⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr h12.le) (cont.continuousOn (s := Icc q1 q2))
  -- a highest point can only be the first
  have key : ∀ m ∈ Icc q1 q2, IsMaxOn P (Icc q1 q2) m → m = q1 := fun m hm top => by
    by_contra hne
    have lt : q1 < m := lt_of_le_of_ne hm.1 (Ne.symm hne)
    obtain ⟨r, hr, hr1, hr2⟩ := ((h m (h1.trans_lt lt)).and_eventually (Ioo_mem_nhdsLT lt)).exists
    exact absurd (top (show r ∈ Icc q1 q2 from ⟨hr1.le, hr2.le.trans hm.2⟩)) (not_le.mpr hr)
  obtain rfl := key m hm top
  refine lt_of_le_of_ne (top ⟨h12.le, le_rfl⟩) fun e => h12.ne' (key q2 ⟨h12.le, le_rfl⟩ fun r hr => ?_)
  show P r ≤ P q2
  rw [e]; exact top hr

/-! ## Two numbers -/

/-- `k w = w / (e^w - 1)` is between `1 - w / 2` and 1, for `w` above 0. -/
lemma small_ratio {w : ℝ} (hw : 0 < w) : 0 < w / (exp w - 1) ∧ w / (exp w - 1) ≤ 1 ∧ 1 - w / 2 ≤ w / (exp w - 1) := by
  have k := add_one_lt_exp hw.ne'
  have p : 0 < exp w - 1 := by linarith
  refine ⟨div_pos hw p, (div_le_one p).mpr (by linarith), ?_⟩
  rw [le_div_iff₀ p]
  -- `(1 - w / 2) (e^w - 1) ≤ w`, or `(2 - w) e^w ≤ 2 + w`
  rcases le_or_gt 2 w with h | h
  · have := mul_nonneg (by linarith : 0 ≤ w / 2 - 1) p.le; linarith
  · have s : MonotoneOn (fun w => 2 + w - (2 - w) * exp w) (Ici (0:ℝ)) := by
      refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (by fun_prop) (by fun_prop) fun x hx => ?_
      rw [interior_Ici] at hx
      have d : HasDerivAt (fun w => 2 + w - (2 - w) * exp w) (1 - (-1 * exp x + (2 - x) * exp x)) x :=
        ((hasDerivAt_id x).const_add 2).sub (((hasDerivAt_id x).const_sub 2).mul (hasDerivAt_exp x))
      rw [d.deriv]
      have k1 := add_one_le_exp (-x)
      have k2 := mul_le_mul_of_nonneg_right k1 (exp_pos x).le
      rw [← exp_add, neg_add_cancel, exp_zero] at k2
      linarith
    have := s (mem_Ici.mpr le_rfl) (mem_Ici.mpr hw.le) hw.le
    simp only [add_zero, sub_zero, exp_zero] at this
    linarith

/-- `q e^(-q)` falls from `q = 1` on. -/
lemma late_factor {Q q : ℝ} (hQ : 1 ≤ Q) (h : Q ≤ q) : q * exp (-q) ≤ Q * exp (-Q) := by
  have k := add_one_le_exp (q - Q)
  have k1 : q ≤ Q * exp (q - Q) := by nlinarith
  calc q * exp (-q) ≤ Q * exp (q - Q) * exp (-q) := mul_le_mul_of_nonneg_right k1 (exp_pos _).le
    _ = Q * exp (-Q) := by rw [mul_assoc, ← exp_add]; ring_nf

/-! ## The numbers of Theorem 10b -/

/-- The most that the log of the time from the offset to an age is, either way, for an age `d > 0` after `x1` and every offset from `e^(-Q)` before `x1` on: `Y_i` on the page.
For `d ≤ 1` it is the larger of `|log d|` and `log (1 + e^(-Q))`. -/
noncomputable def logMost (Q d : ℝ) : ℝ := max |log d| (log (max d 1 + exp (-Q)))

/-- The units known to have failed. -/
def OffsetRow.known (row : OffsetRow) : ℝ :=
  match row.seen with
  | .running _ => 0
  | _ => row.n

/-- The last age that is known of the row. -/
def OffsetRow.endAge (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy x => x
  | .failedBetween _ b => b

/-- The units that were seen running at the age `t` or later. -/
noncomputable def OffsetRow.runningAt (t : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => if t ≤ x then row.n else 0
  | .running x => if t ≤ x then row.n else 0
  | .failedBy _ => 0
  | .failedBetween a _ => if t ≤ a then row.n else 0

/-- What a row adds to `K`: a failure at a known age its count; a range from a later age what the width of the range leaves of it; and a range from `x1` takes something off. -/
noncomputable def OffsetRow.kept (x1 Q B h : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt _ => row.n
  | .failedBetween a b =>
    if x1 < a then row.n * max (1 - B / 2 * log ((b - x1) / (a - x1))) 0
    else if a = x1 then -(row.n * ((1 + h) * logMost Q (b - x1) / (Q - logMost Q (b - x1)))) else 0
  | _ => 0

/-- What a row adds to the first part of `Λ`: those known to have failed by an age after `x1`, times the most that its log is. -/
noncomputable def OffsetRow.logs (x1 Q : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => row.n * logMost Q (x - x1)
  | .running _ => 0
  | .failedBy x => if x = x1 then 0 else row.n * logMost Q (x - x1)
  | .failedBetween _ b => if b = x1 then 0 else row.n * logMost Q (b - x1)

/-- What a row adds to `J`, but for the part with the least time. -/
noncomputable def OffsetRow.steep (x1 h : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => row.n / (x - x1)
  | .failedBetween a _ => if x1 < a then row.n * (1 + h) / (a - x1) else 0
  | _ => 0

/-- `K`. -/
noncomputable def fallK (rows : List OffsetRow) (x1 Q B h : ℝ) : ℝ := (rows.map (OffsetRow.kept x1 Q B h)).sum

/-- `Λ`, for the most `Y` that the log of a later age is. -/
noncomputable def fallLambda (rows : List OffsetRow) (x1 Q Y : ℝ) : ℝ := (rows.map (OffsetRow.logs x1 Q)).sum + (rows.map OffsetRow.known).sum * Y

/-- `J`, for the least time `least` from `x1` to a later age. -/
noncomputable def fallJ (rows : List OffsetRow) (x1 B h least : ℝ) : ℝ := (rows.map (OffsetRow.steep x1 h)).sum + B * (rows.map OffsetRow.known).sum / least

/-! ## A row's part of the slope -/

/-- The hazard summed up to where a unit was last seen running: `Σ n H` over the failures at a known age and the running units, and `Σ n u` over the ranges, on the page. -/
noncomputable def OffsetRow.lived (D : ℝ → ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => row.n * D x
  | .running x => row.n * D x
  | .failedBy _ => 0
  | .failedBetween a _ => row.n * D a

section OneRow

variable {row : OffsetRow} (hr : row.Legal) {x1 q a b : ℝ} (h1 : (x1 : WithTop ℝ) ≤ row.knownBy) (hb : 0 < b)

/-- `d y / d q` in the near chart, but for its sign: the share of the time from the offset that is before `x1`. -/
noncomputable def endShare (q d : ℝ) : ℝ := exp (-q) / (d + exp (-q))

lemma nearCum_at {t : ℝ} (h : 0 < t - x1 + exp (-q)) : nearCum x1 q a b t = exp (a + b * nearAge q (t - x1)) := by
  unfold nearCum; rw [ite_eq_left h]

lemma nearCum_nonneg (t : ℝ) : 0 ≤ nearCum x1 q a b t := by
  unfold nearCum; split_ifs
  · exact (exp_pos _).le
  · exact le_rfl

lemma small_hazard_le {D : ℝ} (hD : 0 ≤ D) : 0 ≤ D / (exp D - 1) ∧ D / (exp D - 1) ≤ 1 := by
  rcases hD.eq_or_lt with rfl | h
  · simp
  · exact ⟨(small_ratio h).1.le, (small_ratio h).2.1⟩

include hr h1 hb in
/-- The slope in `a`: what is known to have failed less what was lived through, at most. -/
lemma slope_a_le : row.slope (fun _ => 1) (fun _ => 1) (nearCum x1 q a b) ≤ row.known - row.lived (nearCum x1 q a b) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hr⟩ := hr
  have hn : 0 < n := hn
  cases seen with
  | failedAt x => simp only [OffsetRow.slope, OffsetRow.known, OffsetRow.lived]; exact le_of_eq (by ring)
  | running x => simp only [OffsetRow.slope, OffsetRow.known, OffsetRow.lived]; exact le_of_eq (by ring)
  | failedBy x =>
    simp only [OffsetRow.slope, OffsetRow.known, OffsetRow.lived]
    have := mul_le_mul_of_nonneg_left (small_hazard_le (nearCum_nonneg (x1 := x1) (q := q) (a := a) (b := b) x)).2 hn.le
    simpa using this
  | failedBetween u v =>
    simp only [OffsetRow.slope, OffsetRow.known, OffsetRow.lived]
    have h1 : x1 ≤ v := WithTop.coe_le_coe.mp h1
    have k : nearCum x1 q a b u < nearCum x1 q a b v := by
      rw [nearCum_is hb, nearCum_is hb]
      exact offsetCum_lt (exp_pos _) hb hr.2.1 (by linarith [exp_pos (-q)])
    have := mul_le_mul_of_nonneg_left (small_hazard_le (sub_nonneg.mpr k.le)).2 hn.le
    simp only [mul_one] at this ⊢
    linarith

lemma rowLived_nonneg (hn : 0 < row.n) : 0 ≤ row.lived (nearCum x1 q a b) := by
  unfold OffsetRow.lived
  split <;> first | exact mul_nonneg hn.le (nearCum_nonneg _) | exact le_rfl

/-- `y` at a later age is `Y_i` at most, either way. -/
lemma nearAge_size {Q d : ℝ} (hq : Q ≤ q) (hd : 0 < d) : |nearAge q d| ≤ logMost Q d := by
  have v0 := exp_pos (-q)
  have vQ : exp (-q) ≤ exp (-Q) := exp_le_exp.mpr (by linarith)
  unfold nearAge logMost
  rw [abs_le]
  constructor
  · have k1 : log d ≤ log (d + exp (-q)) := log_le_log hd (by linarith)
    have k2 := neg_abs_le (log d)
    have k3 := le_max_left |log d| (log (max d 1 + exp (-Q)))
    linarith
  · exact (log_le_log (by linarith) (by linarith [le_max_left d 1])).trans (le_max_right _ _)

lemma endShare_le {d : ℝ} (hd : 0 < d) : 0 < endShare q d ∧ endShare q d ≤ exp (-q) / d := by
  have v0 := exp_pos (-q)
  unfold endShare
  exact ⟨by positivity, by gcongr; linarith⟩

lemma nearAge_first : nearAge q 0 = -q := by unfold nearAge; rw [zero_add, log_exp]

lemma endShare_first : endShare q 0 = 1 := by unfold endShare; rw [zero_add, div_self (exp_ne_zero _)]

end OneRow

/-! ## A bound for each row -/

/-- `b (y + q ρ)`: how the log of the hazard summed up to an age changes along the path on which `(q, b)` moves by `(-q, b)`. It is `0` at `x1`. -/
noncomputable def fallAge (x1 q b t : ℝ) : ℝ := b * (nearAge q (t - x1) + q * endShare q (t - x1))

section Row

variable {x1 Q q a b B Y h least : ℝ}

lemma fallAge_first : fallAge x1 q b x1 = 0 := by unfold fallAge; rw [sub_self, nearAge_first, endShare_first]; ring

lemma fallAge_ge (hQ : 1 ≤ Q) (hq : Q ≤ q) (hb : 0 < b) (hbB : b ≤ B) {t : ℝ} (ht : x1 < t) :
    -(b * logMost Q (t - x1)) ≤ fallAge x1 q b t ∧ -(B * logMost Q (t - x1)) ≤ fallAge x1 q b t := by
  have k := (abs_le.mp (nearAge_size hq (sub_pos.mpr ht))).1
  have k0 := (abs_nonneg _).trans (nearAge_size hq (sub_pos.mpr ht))
  have k1 := mul_pos (by linarith : 0 < q) (endShare_le (q := q) (sub_pos.mpr ht)).1
  have k2 := mul_le_mul_of_nonneg_left (by linarith : -logMost Q (t - x1) ≤ nearAge q (t - x1) + q * endShare q (t - x1)) hb.le
  have k3 := mul_le_mul_of_nonneg_right hbB k0
  unfold fallAge
  constructor <;> linarith

lemma fallAge_le (hQ : 1 ≤ Q) (hq : Q ≤ q) (hb : 0 < b) {t : ℝ} (ht : x1 < t) (hY : logMost Q (t - x1) ≤ Y) (h0 : 0 < least) (hleast : least ≤ t - x1) :
    fallAge x1 q b t ≤ b * Y + q * exp (-q) * b / least := by
  have k := (abs_le.mp (nearAge_size hq (sub_pos.mpr ht))).2
  have k1 := (endShare_le (q := q) (sub_pos.mpr ht)).2
  have k2 : exp (-q) / (t - x1) ≤ exp (-q) / least := by gcongr
  have k3 := mul_le_mul_of_nonneg_left (k1.trans k2) (by linarith : 0 ≤ q)
  have k4 := mul_le_mul_of_nonneg_left (add_le_add (k.trans hY) k3) hb.le
  unfold fallAge
  refine k4.trans (le_of_eq ?_)
  ring

/-- A range from a later age `u` to `v`: with `ω = b (y(v) - y(u))` and `D` the hazard between, `k P ω` is between `1 - ω / 2` and `1 + D`. -/
lemma range_part {u D w : ℝ} (hw : 0 < w) (hD : 0 < D) (e : D = u * (exp w - 1)) :
    max (1 - w / 2) 0 ≤ (u + u / (exp D - 1)) * w ∧ (u + u / (exp D - 1)) * w ≤ 1 + D := by
  have p : 0 < exp w - 1 := by linarith [add_one_lt_exp hw.ne']
  have p' : 0 < exp D - 1 := by linarith [add_one_lt_exp hD.ne']
  obtain ⟨k1, k2, k3⟩ := small_ratio hw
  obtain ⟨m1, m2, -⟩ := small_ratio hD
  have eu : u = D / (exp w - 1) := by rw [e]; field_simp
  -- it is `(D + D / (e^D - 1)) (w / (e^w - 1))`
  have e2 : (u + u / (exp D - 1)) * w = (D + D / (exp D - 1)) * (w / (exp w - 1)) := by
    nth_rewrite 1 2 [eu]; field_simp
  have k4 : 1 ≤ D + D / (exp D - 1) := by
    have : D + D / (exp D - 1) - 1 = (1 - (1 - D) * exp D) / (exp D - 1) := by field_simp; ring
    have k5 : (1 - D) * exp D ≤ 1 := by
      have := mul_le_mul_of_nonneg_right (add_one_le_exp (-D)) (exp_pos D).le
      rw [← exp_add, neg_add_cancel, exp_zero] at this; linarith
    have : 0 ≤ (1 - (1 - D) * exp D) / (exp D - 1) := div_nonneg (by linarith) p'.le
    linarith
  rw [e2]
  constructor
  · have k6 : w / (exp w - 1) ≤ (D + D / (exp D - 1)) * (w / (exp w - 1)) := le_mul_of_one_le_left k1.le k4
    exact max_le (k3.trans k6) (k1.le.trans k6)
  · calc _ ≤ (D + D / (exp D - 1)) * 1 := mul_le_mul_of_nonneg_left k2 (by linarith)
      _ ≤ 1 + D := by linarith

lemma logMost_nonneg (Q d : ℝ) : 0 ≤ logMost Q d := (abs_nonneg _).trans (le_max_left _ _)

lemma part_ge {p d m : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (hm : 0 ≤ m) (h : -m ≤ d) : -m ≤ p * d := by
  have k1 := mul_le_mul_of_nonneg_left h h0
  have k2 := mul_le_mul_of_nonneg_right h1 hm
  linarith

/-- **A row's part of the slope of the profile next to `x1`**: `q v` times its slope in the time `v` from the offset to `x1`, with `b` times that in the shape added, is at least
this. -/
lemma row_falls {row : OffsetRow} (hr : row.Legal) (h1 : (x1 : WithTop ℝ) ≤ row.knownBy) (h0 : row.seen ≠ .failedAt x1)
    (hQ : 1 ≤ Q) (hq : Q ≤ q) (hb : 0 < b) (hbB : b ≤ B) (past : ∀ t, row.KnowsAge t → t < x1 → t ≤ x1 - exp (-Q))
    (hY0 : 0 ≤ Y) (hY : x1 < row.endAge → logMost Q (row.endAge - x1) ≤ Y) (hl0 : 0 < least)
    (hleast : x1 < row.endAge → (∀ u v, row.seen = .failedBetween u v → x1 ≤ u) → least ≤ row.endAge - x1)
    (hh0 : 0 ≤ h) (hh : x1 < row.endAge → nearCum x1 q a b row.endAge ≤ h) (room : ∀ v, row.seen = .failedBetween x1 v → logMost Q (v - x1) < Q) :
    row.kept x1 Q B h - B * row.logs x1 Q - q * exp (-q) * row.steep x1 h - (b * Y + q * exp (-q) * b / least) * row.lived (nearCum x1 q a b) ≤
      row.slope (fun t => 1 + fallAge x1 q b t - q * endShare q (t - x1)) (fallAge x1 q b) (nearCum x1 q a b) := by
  have v0 := exp_pos (-q)
  have vQ : exp (-q) ≤ exp (-Q) := exp_le_exp.mpr (by linarith)
  have q0 : 0 < q := by linarith
  have M0 : 0 ≤ b * Y + q * exp (-q) * b / least := by positivity
  have B0 : 0 < B := hb.trans_le hbB
  have zero : ∀ t, t ≤ x1 - exp (-Q) → nearCum x1 q a b t = 0 := fun t ht => by unfold nearCum; rw [ite_eq_right (by linarith)]
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hr⟩ := hr
  have hn : 0 < n := hn
  cases seen with
  | failedAt x =>
    have hx : x1 < x := lt_of_le_of_ne (WithTop.coe_le_coe.mp h1) fun e => h0 (by rw [e])
    simp only [OffsetRow.endAge] at hY hleast hh
    simp only [OffsetRow.kept, OffsetRow.logs, OffsetRow.steep, OffsetRow.lived, OffsetRow.slope]
    have k1 := (fallAge_ge (B := B) hQ hq hb hbB hx).2
    have k2 := mul_le_mul_of_nonneg_left (fallAge_le hQ hq hb hx (hY hx) hl0 (hleast hx fun u v e => by cases e)) (nearCum_nonneg (x1 := x1) (q := q) (a := a) (b := b) x)
    have k3 := mul_le_mul_of_nonneg_left (endShare_le (q := q) (sub_pos.mpr hx)).2 q0.le
    have k4 := mul_le_mul_of_nonneg_left (sub_nonneg.mpr (add_le_add (add_le_add k1 k2) k3)) hn.le
    rw [mul_zero] at k4
    have e : n / (x - x1) = n * (1 / (x - x1)) := by ring
    have e2 : q * (exp (-q) / (x - x1)) = q * exp (-q) * (1 / (x - x1)) := by ring
    rw [e]; rw [e2] at k4
    linarith
  | running x =>
    simp only [OffsetRow.endAge] at hY hleast hh
    simp only [OffsetRow.kept, OffsetRow.logs, OffsetRow.steep, OffsetRow.lived, OffsetRow.slope]
    rcases lt_trichotomy x x1 with hx | rfl | hx
    · rw [zero x (past x rfl hx)]; simp
    · rw [fallAge_first]
      have := mul_nonneg M0 (mul_nonneg hn.le (nearCum_nonneg (x1 := x) (q := q) (a := a) (b := b) x))
      linarith
    · have k2 := mul_le_mul_of_nonneg_left (fallAge_le hQ hq hb hx (hY hx) hl0 (hleast hx fun u v e => by cases e)) (nearCum_nonneg (x1 := x1) (q := q) (a := a) (b := b) x)
      have k4 := mul_le_mul_of_nonneg_left k2 hn.le
      linarith
  | failedBy x =>
    simp only [OffsetRow.endAge] at hY hleast hh
    simp only [OffsetRow.kept, OffsetRow.logs, OffsetRow.steep, OffsetRow.lived, OffsetRow.slope]
    have hx : x1 ≤ x := WithTop.coe_le_coe.mp h1
    rcases hx.eq_or_lt with rfl | hx
    · rw [fallAge_first]; simp
    · rw [ite_eq_right hx.ne', mul_div_right_comm (nearCum x1 q a b x)]
      have k := small_hazard_le (nearCum_nonneg (x1 := x1) (q := q) (a := a) (b := b) x)
      have k2 := part_ge k.1 k.2 (mul_nonneg B0.le (logMost_nonneg Q (x - x1))) (fallAge_ge (B := B) hQ hq hb hbB hx).2
      have k3 := mul_le_mul_of_nonneg_left k2 hn.le
      linarith
  | failedBetween u v =>
    simp only [OffsetRow.endAge] at hY hleast hh
    simp only [OffsetRow.kept, OffsetRow.logs, OffsetRow.steep, OffsetRow.lived, OffsetRow.slope]
    have hv : x1 ≤ v := WithTop.coe_le_coe.mp h1
    have huv : u < v := hr.2.1
    have cv := nearCum_nonneg (x1 := x1) (q := q) (a := a) (b := b) v
    have kv := small_hazard_le cv
    rcases lt_trichotomy u x1 with hu | rfl | hu
    · -- the offset is past the start
      rw [zero u (past u (Or.inl rfl) hu), ite_eq_right hu.not_gt, ite_eq_right hu.not_gt, ite_eq_right hu.ne, sub_zero, zero_mul, sub_zero, sub_zero, mul_div_right_comm (nearCum x1 q a b v)]
      rcases hv.eq_or_lt with rfl | hv
      · rw [fallAge_first]; simp
      · rw [ite_eq_right hv.ne']
        have k2 := part_ge kv.1 kv.2 (mul_nonneg B0.le (logMost_nonneg Q (v - x1))) (fallAge_ge (B := B) hQ hq hb hbB hv).2
        have k3 := mul_le_mul_of_nonneg_left k2 hn.le
        linarith
    · -- a range from `x1`
      have hv : u < v := huv
      have pu : 0 < u - u + exp (-q) := by linarith
      have pv : 0 < v - u + exp (-q) := by linarith
      set w := b * (nearAge q (v - u) + q) with hw
      have Yv := abs_le.mp (nearAge_size hq (sub_pos.mpr hv))
      have rm := room v rfl
      have w0 : 0 < nearAge q (v - u) + q := by linarith
      have w1 : 0 < w := mul_pos hb w0
      have eu := nearCum_at (a := a) (b := b) pu
      rw [sub_self, nearAge_first] at eu
      have ev := nearCum_at (a := a) (b := b) pv
      have cu : 0 < nearCum u q a b u := by rw [eu]; exact exp_pos _
      have e1 : nearCum u q a b v = nearCum u q a b u * exp w := by rw [ev, eu, ← exp_add, hw]; ring_nf
      have e2 : nearCum u q a b v - nearCum u q a b u = nearCum u q a b u * (exp w - 1) := by rw [e1]; ring
      have pw : w < exp w - 1 := by linarith [add_one_lt_exp w1.ne']
      have D0 : 0 < nearCum u q a b v - nearCum u q a b u := by rw [e2]; exact mul_pos cu (w1.trans pw)
      set D := nearCum u q a b v - nearCum u q a b u with hD
      have pD : D < exp D - 1 := by linarith [add_one_lt_exp D0.ne']
      -- the two parts
      have k1 := small_hazard_le D0.le
      have k2 := part_ge k1.1 k1.2 (mul_nonneg B0.le (logMost_nonneg Q (v - u))) (fallAge_ge (B := B) hQ hq hb hbB hv).2
      have k3 : nearCum u q a b u / (exp D - 1) * b ≤ 1 / (Q - logMost Q (v - u)) := by
        have m1 : nearCum u q a b u / (exp D - 1) ≤ 1 / w := by
          rw [div_le_div_iff₀ (D0.trans pD) w1]
          have := mul_le_mul_of_nonneg_left pw.le cu.le
          linarith
        have m2 := mul_le_mul_of_nonneg_right m1 hb.le
        refine m2.trans ?_
        rw [hw, one_div, mul_inv, mul_comm b⁻¹, mul_assoc, inv_mul_cancel₀ hb.ne', mul_one, ← one_div]
        exact one_div_le_one_div_of_le (by linarith) (by linarith)
      have k4 := mul_le_mul_of_nonneg_left (fallAge_ge (B := B) hQ hq hb hbB hv).1 (div_nonneg cu.le (D0.trans pD).le)
      have k5 := mul_le_mul_of_nonneg_right k3 (logMost_nonneg Q (v - u))
      have k6 : 1 / (Q - logMost Q (v - u)) * logMost Q (v - u) ≤ (1 + h) * logMost Q (v - u) / (Q - logMost Q (v - u)) := by
        have : 0 < Q - logMost Q (v - u) := by linarith
        rw [one_div_mul_eq_div]
        have := logMost_nonneg Q (v - u)
        gcongr
        nlinarith
      have e3 : nearCum u q a b v * fallAge u q b v / (exp D - 1) = D / (exp D - 1) * fallAge u q b v + nearCum u q a b u / (exp D - 1) * fallAge u q b v := by
        rw [hD]; ring
      rw [fallAge_first, ite_eq_right (lt_irrefl u), ite_eq_right (lt_irrefl u), ite_eq_left rfl, ite_eq_right hv.ne']
      simp only [mul_zero, sub_zero]
      rw [e3]
      have k7 : -((1 + h) * logMost Q (v - u) / (Q - logMost Q (v - u))) - B * logMost Q (v - u) ≤
          D / (exp D - 1) * fallAge u q b v + nearCum u q a b u / (exp D - 1) * fallAge u q b v := by linarith
      have k8 := mul_le_mul_of_nonneg_left k7 hn.le
      have k9 := mul_nonneg M0 (mul_nonneg hn.le cu.le)
      linarith
    · -- a range from a later age
      have hv : x1 < v := hu.trans huv
      have pu : 0 < u - x1 + exp (-q) := by linarith
      have pv : 0 < v - x1 + exp (-q) := by linarith
      have w0 : 0 < nearAge q (v - x1) - nearAge q (u - x1) := sub_pos.mpr (nearAge_lt pu (by linarith))
      set w := b * (nearAge q (v - x1) - nearAge q (u - x1)) with hw
      have w1 : 0 < w := mul_pos hb w0
      have eu := nearCum_at (a := a) (b := b) pu
      have ev := nearCum_at (a := a) (b := b) pv
      have cu : 0 < nearCum x1 q a b u := by rw [eu]; exact exp_pos _
      have e1 : nearCum x1 q a b v = nearCum x1 q a b u * exp w := by rw [ev, eu, ← exp_add, hw]; ring_nf
      have e2 : nearCum x1 q a b v - nearCum x1 q a b u = nearCum x1 q a b u * (exp w - 1) := by rw [e1]; ring
      have pw : w < exp w - 1 := by linarith [add_one_lt_exp w1.ne']
      have D0 : 0 < nearCum x1 q a b v - nearCum x1 q a b u := by rw [e2]; exact mul_pos cu (w1.trans pw)
      have Dh : nearCum x1 q a b v - nearCum x1 q a b u ≤ h := by linarith [hh hv]
      set D := nearCum x1 q a b v - nearCum x1 q a b u with hD
      set U := nearCum x1 q a b u with hU
      have pD : D < exp D - 1 := by linarith [add_one_lt_exp D0.ne']
      obtain ⟨r1, r2⟩ := range_part w1 D0 e2
      -- the width of the range is at most that of the times from `x1`
      have k1 : max (1 - B / 2 * log ((v - x1) / (u - x1))) 0 ≤ max (1 - w / 2) 0 := by
        refine max_le_max ?_ le_rfl
        have m1 : nearAge q (v - x1) - nearAge q (u - x1) ≤ log ((v - x1) / (u - x1)) := by
          unfold nearAge
          rw [← log_div pv.ne' pu.ne']
          refine log_le_log (div_pos pv pu) ?_
          rw [div_le_div_iff₀ pu (by linarith)]
          nlinarith
        have m2 := mul_le_mul hbB m1 w0.le B0.le
        linarith
      -- and the time to its start
      have k2 : b * (endShare q (u - x1) - endShare q (v - x1)) ≤ exp (-q) / (u - x1) * w := by
        have m1 : 1 - (u - x1 + exp (-q)) / (v - x1 + exp (-q)) ≤ nearAge q (v - x1) - nearAge q (u - x1) := by
          have := log_le_sub_one_of_pos (div_pos pu pv)
          rw [log_div pu.ne' pv.ne'] at this
          unfold nearAge; linarith
        have m2 : endShare q (u - x1) - endShare q (v - x1) = endShare q (u - x1) * (1 - (u - x1 + exp (-q)) / (v - x1 + exp (-q))) := by
          unfold endShare; field_simp
        have m3 := endShare_le (q := q) (sub_pos.mpr hu)
        have m4 : endShare q (u - x1) * (1 - (u - x1 + exp (-q)) / (v - x1 + exp (-q))) ≤ exp (-q) / (u - x1) * (nearAge q (v - x1) - nearAge q (u - x1)) :=
          (mul_le_mul_of_nonneg_left m1 m3.1.le).trans (mul_le_mul_of_nonneg_right m3.2 w0.le)
        have m5 := mul_le_mul_of_nonneg_left m4 hb.le
        rw [m2]; linarith
      set P := U + U / (exp D - 1) with hP
      have P0 : 0 < P := by have := div_pos cu (D0.trans pD); linarith
      have k3 := small_hazard_le D0.le
      have k4 := part_ge k3.1 k3.2 (mul_nonneg B0.le (logMost_nonneg Q (v - x1))) (fallAge_ge (B := B) hQ hq hb hbB hv).2
      have k5 := mul_le_mul_of_nonneg_left (fallAge_le hQ hq hb hv (hY hv) hl0 (hleast hv fun u' v' e => by cases e; exact hu.le)) cu.le
      have k6 : fallAge x1 q b v - fallAge x1 q b u = w - q * (b * (endShare q (u - x1) - endShare q (v - x1))) := by unfold fallAge; rw [hw]; ring
      have k7 : P * (q * (b * (endShare q (u - x1) - endShare q (v - x1)))) ≤ q * exp (-q) * ((1 + h) / (u - x1)) := by
        have hu0 : 0 < u - x1 := by linarith
        calc P * (q * (b * (endShare q (u - x1) - endShare q (v - x1)))) ≤ P * (q * (exp (-q) / (u - x1) * w)) := by gcongr
          _ = q * (exp (-q) / (u - x1)) * (P * w) := by ring
          _ ≤ q * (exp (-q) / (u - x1)) * (1 + h) := by
            have : P * w ≤ 1 + h := r2.trans (by linarith)
            gcongr
          _ = _ := by ring
      have e3 : (nearCum x1 q a b v * fallAge x1 q b v - U * fallAge x1 q b u) / (exp D - 1) - U * fallAge x1 q b u =
          D / (exp D - 1) * fallAge x1 q b v - U * fallAge x1 q b v + (P * w - P * (q * (b * (endShare q (u - x1) - endShare q (v - x1))))) := by
        have e4 : nearCum x1 q a b v = D + U := by rw [hD]; ring
        rw [← mul_sub, ← k6, hP, e4]; ring
      rw [ite_eq_left hu, ite_eq_left hu, ite_eq_right hv.ne', e3]
      have k8 : max (1 - B / 2 * log ((v - x1) / (u - x1))) 0 - B * logMost Q (v - x1) - q * exp (-q) * ((1 + h) / (u - x1)) - (b * Y + q * exp (-q) * b / least) * U ≤
          D / (exp D - 1) * fallAge x1 q b v - U * fallAge x1 q b v + (P * w - P * (q * (b * (endShare q (u - x1) - endShare q (v - x1))))) := by
        have := k1.trans r1
        linarith
      have k9 := mul_le_mul_of_nonneg_left k8 hn.le
      refine (le_of_eq ?_).trans k9
      ring

end Row

/-! ## The slope in the offset, and Theorem 10b -/

lemma nearAge_slope {q d : ℝ} (h : 0 < d + exp (-q)) : HasDerivAt (fun q => nearAge q d) (-endShare q d) q := by
  unfold nearAge endShare
  have k : HasDerivAt (fun q => d + exp (-q)) (exp (-q) * -1) q := ((hasDerivAt_neg q).exp).const_add d
  exact (k.log h.ne').congr_deriv (by ring)

section Falls

variable {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥)
include H hl

/-- The slope in `q`, with `(a, b)` held, where the offset is not at an age. -/
lemma near_slope_q {q a b : ℝ} (hb : 0 < b) (off : ∀ row ∈ rows, ∀ t, row.KnowsAge t → t - x1 + exp (-q) ≠ 0) :
    HasDerivAt (fun q => nearLogLik rows x1 q a b)
      (rows.map (OffsetRow.slope (fun t => (1 - b) * endShare q (t - x1)) (fun t => -(b * endShare q (t - x1))) (nearCum x1 q a b))).sum q := by
  refine slopes_add fun row hrow => ?_
  have pos : ∀ t, x1 ≤ t → 0 < nearCum x1 q a b t := fun t ht => by
    rw [nearCum_at (by linarith [exp_pos (-q)])]; exact exp_pos _
  have h1 := H.first row hrow
  have h2 := (H.legal row hrow).2
  refine row_slope (hl row hrow) (g := fun q => nearHaz x1 q a b) (D := fun q => nearCum x1 q a b) (fun x e => ?_) (fun t ht => ?_) (fun x e => ?_) fun u v e => ?_
  · unfold OffsetRow.knownBy at h1; rw [e] at h1
    have h1 : x1 ≤ x := WithTop.coe_le_coe.mp h1
    have k := nearAge_slope (q := q) (d := x - x1) (by linarith [exp_pos (-q)])
    exact (((k.const_mul b).const_add (a + log b)).sub k).congr_deriv (by ring)
  · rcases (off row hrow t ht).lt_or_gt with h | h
    · -- the offset is past it
      have ev : (fun q => nearCum x1 q a b t) =ᶠ[𝓝 q] fun _ => 0 := by
        have c : ContinuousAt (fun q => t - x1 + exp (-q)) q := by fun_prop
        filter_upwards [c.eventually_lt_const h] with r hr
        unfold nearCum; rw [ite_eq_right (by linarith)]
      have e0 : nearCum x1 q a b t = 0 := by unfold nearCum; rw [ite_eq_right (by linarith)]
      simp only [e0, zero_mul]
      exact (hasDerivAt_const q (0:ℝ)).congr_of_eventuallyEq ev
    · have ev : (fun q => nearCum x1 q a b t) =ᶠ[𝓝 q] fun q => exp (a + b * nearAge q (t - x1)) := by
        have c : ContinuousAt (fun q => t - x1 + exp (-q)) q := by fun_prop
        filter_upwards [c.eventually_const_lt h] with r hr using nearCum_at hr
      refine HasDerivAt.congr_of_eventuallyEq ?_ ev
      simp only [nearCum_at h]
      have k0 : HasDerivAt (fun q => a + b * nearAge q (t - x1)) (-(b * endShare q (t - x1))) q :=
        (((nearAge_slope h).const_mul b).const_add a).congr_deriv (by ring)
      exact k0.exp
  · unfold OffsetRow.knownBy at h1; rw [e] at h1
    exact pos x (WithTop.coe_le_coe.mp h1)
  · unfold OffsetRow.knownBy at h1; rw [e] at h1 h2
    show nearCum _ _ _ _ _ < nearCum _ _ _ _ _
    rw [nearCum_is hb, nearCum_is hb]
    exact offsetCum_lt (exp_pos _) hb h2.2.1 (by have : x1 ≤ v := WithTop.coe_le_coe.mp h1
                                                 linarith [exp_pos (-q)])

omit hl in
/-- The best shape's hazard summed up to an age is bounded by what those that were seen running have together. -/
lemma cum_at_most {q a b B h last t u : ℝ} (hb : 0 < b) (hbB : b ≤ B)
    (all : (rows.map (OffsetRow.lived (nearCum x1 q a b))).sum ≤ (rows.map OffsetRow.known).sum)
    (ht : x1 < t) (some : 0 < (rows.map (OffsetRow.runningAt t)).sum) (hu : x1 < u) (hlast : u - x1 ≤ last)
    (hh : (rows.map OffsetRow.known).sum / (rows.map (OffsetRow.runningAt t)).sum * max 1 (last / (t - x1)) ^ B ≤ h) : nearCum x1 q a b u ≤ h := by
  have v0 := exp_pos (-q)
  have mono : ∀ {s t : ℝ}, s ≤ t → nearCum x1 q a b s ≤ nearCum x1 q a b t := fun h => by
    rw [nearCum_is hb, nearCum_is hb]; exact offsetCum_le (exp_pos _) hb h
  have k1 : (rows.map (OffsetRow.runningAt t)).sum * nearCum x1 q a b t ≤ (rows.map OffsetRow.known).sum := by
    refine le_trans ?_ all
    rw [← List.sum_map_mul_right]
    refine List.sum_le_sum fun row hrow => ?_
    have hn := (H.legal row hrow).1.le
    have p := nearCum_nonneg (x1 := x1) (q := q) (a := a) (b := b)
    unfold OffsetRow.runningAt OffsetRow.lived
    split
    · split_ifs with c
      · exact mul_le_mul_of_nonneg_left (mono c) hn
      · rw [zero_mul]; exact mul_nonneg hn (p _)
    · split_ifs with c
      · exact mul_le_mul_of_nonneg_left (mono c) hn
      · rw [zero_mul]; exact mul_nonneg hn (p _)
    · simp
    · split_ifs with c
      · exact mul_le_mul_of_nonneg_left (mono c) hn
      · rw [zero_mul]; exact mul_nonneg hn (p _)
  have k2 : nearCum x1 q a b t ≤ (rows.map OffsetRow.known).sum / (rows.map (OffsetRow.runningAt t)).sum := by
    rw [le_div_iff₀ some]; linarith
  have pt : 0 < t - x1 + exp (-q) := by linarith
  have pu : 0 < u - x1 + exp (-q) := by linarith
  have ct : 0 < nearCum x1 q a b t := by rw [nearCum_at pt]; exact exp_pos _
  have m1 : 1 ≤ max 1 (last / (t - x1)) := le_max_left _ _
  have k3 : nearCum x1 q a b u ≤ nearCum x1 q a b t * max 1 (last / (t - x1)) ^ B := by
    have e : nearCum x1 q a b u = nearCum x1 q a b t * exp (b * (nearAge q (u - x1) - nearAge q (t - x1))) := by
      rw [nearCum_at pt, nearCum_at pu, ← exp_add]; ring_nf
    rw [e]
    refine mul_le_mul_of_nonneg_left ?_ ct.le
    rw [rpow_def_of_pos (by linarith)]
    refine exp_le_exp.mpr ?_
    have m2 : nearAge q (u - x1) - nearAge q (t - x1) ≤ log (max 1 (last / (t - x1))) := by
      unfold nearAge
      rw [← log_div pu.ne' pt.ne']
      refine log_le_log (div_pos pu pt) ?_
      rcases le_or_gt u t with c | c
      · exact le_max_of_le_left ((div_le_one pt).mpr (by linarith))
      · refine le_max_of_le_right ?_
        rw [div_le_div_iff₀ pt (by linarith)]
        have : 0 < t - x1 := by linarith
        nlinarith
    have m3 := log_nonneg m1
    have m4 := mul_le_mul_of_nonneg_left m2 hb.le
    have m5 := mul_le_mul_of_nonneg_right hbB m3
    linarith
  refine k3.trans (le_trans ?_ hh)
  exact mul_le_mul_of_nonneg_right k2 (by positivity)

/-- **Next to a first failure known by an age alone the likelihood falls all the way (Theorem 10b).** -/
theorem falls_next_to_first (noExact : ∀ row ∈ rows, row.seen ≠ .failedAt x1)
    (later : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 < a ∧ row.seen = .failedBetween a b)
    (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta) {Q B Y h least last t : ℝ} (hQ : 1 ≤ Q)
    (past : ∀ row ∈ rows, ∀ t, row.KnowsAge t → t < x1 → t ≤ x1 - exp (-Q))
    (shape : ∀ q ≥ Q, ∀ alpha beta, IsBestAt rows (x1 - exp (-q)) alpha beta → beta ≤ B)
    (hlast : ∀ row ∈ rows, row.endAge - x1 ≤ last)
    (hY : ∀ row ∈ rows, x1 < row.endAge → logMost Q (row.endAge - x1) ≤ Y)
    (least0 : 0 < least) (hleast : ∀ row ∈ rows, x1 < row.endAge → (∀ u v, row.seen = .failedBetween u v → x1 ≤ u) → least ≤ row.endAge - x1)
    (room : ∀ row ∈ rows, ∀ v, row.seen = .failedBetween x1 v → logMost Q (v - x1) < Q)
    (ht : x1 < t) (some : 0 < (rows.map (OffsetRow.runningAt t)).sum)
    (hh : (rows.map OffsetRow.known).sum / (rows.map (OffsetRow.runningAt t)).sum * max 1 (last / (t - x1)) ^ B ≤ h)
    (enough : 0 < fallK rows x1 Q B h - B * fallLambda rows x1 Q Y - Q * exp (-Q) * fallJ rows x1 B h least) :
    StrictAntiOn (offsetProfile rows x1) (Ici (exp Q)) := by
  have hd : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b := by
    obtain ⟨row, hrow, h | ⟨a, b, h, e⟩⟩ := later
    · exact ⟨row, hrow, Or.inl h⟩
    · exact ⟨row, hrow, Or.inr ⟨a, b, h.le, e⟩⟩
  have Y0 : 0 ≤ Y := by
    obtain ⟨row, hrow, h⟩ := later
    refine (logMost_nonneg _ _).trans (hY row hrow ?_)
    have h1 := H.first row hrow
    have h2 := (H.legal row hrow).2
    unfold OffsetRow.endAge
    rcases h with ⟨x, e⟩ | ⟨a, b, h, e⟩
    · unfold OffsetRow.knownBy at h1; rw [e] at h1 ⊢
      exact lt_of_le_of_ne (WithTop.coe_le_coe.mp h1) fun e' => noExact row hrow (by rw [e, e'])
    · rw [e] at h2 ⊢; exact h.trans h2.2.1
  have pos : ∀ (f : OffsetRow → ℝ), (∀ row ∈ rows, 0 ≤ f row) → 0 ≤ (rows.map f).sum := fun f hf =>
    List.sum_nonneg fun y hy => by obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy; exact hf row hrow
  have N0 : 0 ≤ (rows.map OffsetRow.known).sum := pos _ fun row hrow => by
    have := (H.legal row hrow).1.le
    unfold OffsetRow.known; split <;> simp [this]
  have h0 : 0 ≤ h := le_trans (by have := le_max_left 1 (last / (t - x1)); positivity) hh
  have J0 : 0 < B → 0 ≤ fallJ rows x1 B h least := fun hB => by
    refine add_nonneg (pos _ fun row hrow => ?_) (by positivity)
    have hn := (H.legal row hrow).1.le
    have h1 := H.first row hrow
    unfold OffsetRow.steep; unfold OffsetRow.knownBy at h1
    split
    · next x e => rw [e] at h1; exact div_nonneg hn (sub_nonneg.mpr (WithTop.coe_le_coe.mp h1))
    · split_ifs with c
      · exact div_nonneg (mul_nonneg hn (by linarith)) (by linarith)
      · exact le_rfl
    · exact le_rfl
  have main : StrictAntiOn (fun q => offsetProfile rows x1 (exp q)) (Ici Q) := by
    refine falls_of_higher_before (profile_moves H hl hd best) fun q hq => ?_
    obtain ⟨⟨a, b⟩, hb, top, e, isBest⟩ := near_best H best q
    simp only at hb top e isBest
    have hbB := shape q hq.le _ _ isBest
    have B0 : 0 < B := hb.trans_le hbB
    have q0 : 0 < q := by linarith
    -- at the best `(a, b)` both slopes are 0
    obtain ⟨dA, dB⟩ := near_slopes H hl (q := q) (a := a) hb
    have zA : nearSlopeA rows x1 q a b = 0 := by
      have m : IsLocalMax (fun a => nearLogLik rows x1 q a b) a := Eventually.of_forall fun a' => top a' b hb
      exact m.hasDerivAt_eq_zero dA
    have zB : nearSlopeB rows x1 q a b = 0 := by
      have m : IsLocalMax (fun b => nearLogLik rows x1 q a b) b := by
        filter_upwards [isOpen_Ioi.mem_nhds (show b ∈ Ioi 0 from hb)] with b' hb' using top a b' hb'
      exact m.hasDerivAt_eq_zero dB
    have all : (rows.map (OffsetRow.lived (nearCum x1 q a b))).sum ≤ (rows.map OffsetRow.known).sum := by
      have k := List.sum_le_sum fun row hrow => slope_a_le (q := q) (a := a) (H.legal row hrow) (H.first row hrow) hb
      rw [sum_minus] at k
      unfold nearSlopeA at zA
      linarith
    have cum : ∀ u, x1 < u → u - x1 ≤ last → nearCum x1 q a b u ≤ h := fun u hu hu' => cum_at_most H hb hbB all ht some hu hu' hh
    -- the rows together
    have k := List.sum_le_sum fun row hrow => row_falls (a := a) (h := h) (H.legal row hrow) (H.first row hrow) (noExact row hrow) hQ hq.le hb hbB
      (past row hrow) Y0 (hY row hrow) least0 (hleast row hrow) h0 (fun c => cum _ c (hlast row hrow)) (room row hrow)
    rw [sum_minus, sum_minus, sum_minus, List.sum_map_mul_left, List.sum_map_mul_left, List.sum_map_mul_left] at k
    have off : ∀ row ∈ rows, ∀ t, row.KnowsAge t → t - x1 + exp (-q) ≠ 0 := fun row hrow t ht => by
      have v0 := exp_pos (-q)
      rcases lt_or_ge t x1 with c | c
      · have := past row hrow t ht c
        have : exp (-q) < exp (-Q) := exp_lt_exp.mpr (by linarith)
        exact (by linarith : t - x1 + exp (-q) < 0).ne
      · exact (by linarith : 0 < t - x1 + exp (-q)).ne'
    have dq := near_slope_q H hl (a := a) hb off
    set S := (rows.map (OffsetRow.slope (fun t => (1 - b) * endShare q (t - x1)) (fun t => -(b * endShare q (t - x1))) (nearCum x1 q a b))).sum with hS
    have same : (rows.map (OffsetRow.slope (fun t => 1 + fallAge x1 q b t - q * endShare q (t - x1)) (fallAge x1 q b) (nearCum x1 q a b))).sum = b * nearSlopeB rows x1 q a b - q * S := by
      rw [hS, nearSlopeB, ← List.sum_map_mul_left, ← List.sum_map_mul_left, ← sum_minus]
      congr 1
      refine List.map_congr_left fun row _ => ?_
      obtain ⟨seen, l, r, n⟩ := row
      have eb : b * (1 / b) = 1 := by field_simp
      cases seen <;> simp only [OffsetRow.slope, fallAge]
      · linear_combination (-n) * eb
      all_goals ring
    rw [same, zB, mul_zero, zero_sub] at k
    have k1 : 0 < -(q * S) := by
      refine lt_of_lt_of_le ?_ k
      have m1 := mul_le_mul_of_nonneg_right (late_factor hQ hq.le) (J0 B0)
      have c0 : 0 < q * exp (-q) := by positivity
      have m2 : (b * Y + q * exp (-q) * b / least) * (rows.map (OffsetRow.lived (nearCum x1 q a b))).sum ≤
          (B * Y + q * exp (-q) * B / least) * (rows.map OffsetRow.known).sum := by
        gcongr
        exact pos _ fun row hrow => rowLived_nonneg (H.legal row hrow).1
      unfold fallK fallLambda at enough
      have m3 : (B * Y + q * exp (-q) * B / least) * (rows.map OffsetRow.known).sum =
          B * ((rows.map OffsetRow.known).sum * Y) + q * exp (-q) * (B * (rows.map OffsetRow.known).sum / least) := by ring
      have m4 : q * exp (-q) * fallJ rows x1 B h least = q * exp (-q) * (rows.map (OffsetRow.steep x1 h)).sum + q * exp (-q) * (B * (rows.map OffsetRow.known).sum / least) := by
        unfold fallJ; ring
      linarith
    have neg : S < 0 := by
      by_contra c
      have := mul_nonneg q0.le (not_lt.mp c)
      linarith
    -- so a little further from `x1` it is higher
    have ev := (hasDerivAt_iff_tendsto_slope.mp dq).eventually_lt_const neg
    have ev2 := (ev.filter_mono (nhdsWithin_mono _ (fun x (hx : x < q) => ne_of_lt hx) : 𝓝[<] q ≤ _)).and self_mem_nhdsWithin
    refine (ev2.mono fun r hr => ?_).frequently
    have hr2 : r < q := hr.2
    have hr1 := hr.1
    rw [slope_def_field, div_lt_iff_of_neg (by linarith), zero_mul] at hr1
    obtain ⟨p, -, top', e', -⟩ := near_best H best r
    rw [e, e']
    exact (sub_pos.mp hr1).trans_le (top' a b hb)
  intro s hs s' hs' hss
  have hs : exp Q ≤ s := hs
  have s0 : 0 < s := (exp_pos Q).trans_le hs
  have k := main (show log s ∈ Ici Q from (le_log_iff_exp_le s0).mpr hs) (show log s' ∈ Ici Q from (le_log_iff_exp_le (s0.trans hss)).mpr (hs.trans hss.le)) (log_lt_log s0 hss)
  simpa only [exp_log s0, exp_log (s0.trans hss)] using k

end Falls

/-! ## With the bound on the shape as it is checked -/

/-- What is checked of the shape `B` over all offsets from `x1 - e^(-Q)` to `x1`: with `a1 < a2`, at each of them the slope of the log-likelihood in `a` is above 0 at `a1` and
below 0 at `a2`, and that in the shape is below 0 for every `a` between them. -/
def ShapesBelow (rows : List OffsetRow) (x1 Q B a1 a2 : ℝ) : Prop :=
  a1 < a2 ∧ ∀ q ≥ Q, 0 < nearSlopeA rows x1 q a1 B ∧ nearSlopeA rows x1 q a2 B < 0 ∧ ∀ a ∈ Icc a1 a2, nearSlopeB rows x1 q a B < 0

section Joined

variable {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta)
include H hl

/-- Then the best shape is below `B` at each of these offsets. -/
theorem ShapesBelow.shape {Q B a1 a2 : ℝ} (hB : 0 < B) (h : ShapesBelow rows x1 Q B a1 a2) : ∀ q ≥ Q, ∀ alpha beta, IsBestAt rows (x1 - exp (-q)) alpha beta → beta < B :=
  fun q hq _ _ hb => best_shape_below H hl hB h.1 (h.2 q hq).1 (h.2 q hq).2.1 (h.2 q hq).2.2 hb

include best

/-- **Theorem 10a, as it is used.** From the offset `x1 - e^(-Q)` on the likelihood, with the best scale and shape at each offset, rises all the way to an exact first failure, if
`ShapesBelow` holds for a shape `B < 1` and `e^(-Q) B S < n1 (1 - B) - m B`. -/
theorem rises_to_first_failure {Q B a1 a2 : ℝ} (hB : 0 < B) (hB1 : B < 1) (h : ShapesBelow rows x1 Q B a1 a2)
    (enough : 0 < (rows.map (OffsetRow.exactFirst x1)).sum * (1 - B) - (rows.map (OffsetRow.foundFirst x1)).sum * B - exp (-Q) * ((rows.map (OffsetRow.foundLater x1)).sum * B)) :
    StrictMonoOn (offsetProfile rows x1) (Ici (exp Q)) := by
  have k := rises_next_to_failure H hl best (V := exp (-Q)) (B := B) (exp_pos _) (fun gamma alpha beta h1 h2 hb => ?_) hB1 (by linarith)
  · rwa [exp_neg, one_div, inv_inv] at k
  · have p : 0 < x1 - gamma := sub_pos.mpr h2
    refine (h.shape H hl hB (-log (x1 - gamma)) ?_ alpha beta ?_).le
    · have := log_le_log p (by linarith : x1 - gamma ≤ exp (-Q))
      rw [log_exp] at this; show Q ≤ _; linarith
    · rwa [neg_neg, exp_log p, sub_sub_cancel]

/-- **Theorem 10b, as it is used.** From the offset `x1 - e^(-Q)` on the likelihood, with the best scale and shape at each offset, falls all the way to the first age by which a
unit was found failed, where none is known to have failed at that age or before it, if `ShapesBelow` holds for a shape `B` and `K - B Λ - Q e^(-Q) J > 0`. -/
theorem falls_to_first_found (noExact : ∀ row ∈ rows, row.seen ≠ .failedAt x1)
    (later : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 < a ∧ row.seen = .failedBetween a b)
    {Q B a1 a2 Y h least last t : ℝ} (hQ : 1 ≤ Q) (past : ∀ row ∈ rows, ∀ t, row.KnowsAge t → t < x1 → t ≤ x1 - exp (-Q)) (hB : 0 < B) (hs : ShapesBelow rows x1 Q B a1 a2)
    (hlast : ∀ row ∈ rows, row.endAge - x1 ≤ last)
    (hY : ∀ row ∈ rows, x1 < row.endAge → logMost Q (row.endAge - x1) ≤ Y)
    (least0 : 0 < least) (hleast : ∀ row ∈ rows, x1 < row.endAge → (∀ u v, row.seen = .failedBetween u v → x1 ≤ u) → least ≤ row.endAge - x1)
    (room : ∀ row ∈ rows, ∀ v, row.seen = .failedBetween x1 v → logMost Q (v - x1) < Q)
    (ht : x1 < t) (some : 0 < (rows.map (OffsetRow.runningAt t)).sum)
    (hh : (rows.map OffsetRow.known).sum / (rows.map (OffsetRow.runningAt t)).sum * max 1 (last / (t - x1)) ^ B ≤ h)
    (enough : 0 < fallK rows x1 Q B h - B * fallLambda rows x1 Q Y - Q * exp (-Q) * fallJ rows x1 B h least) :
    StrictAntiOn (offsetProfile rows x1) (Ici (exp Q)) :=
  falls_next_to_first H hl noExact later best hQ past (fun q hq _ _ hb => (hs.shape H hl hB q hq _ _ hb).le) hlast hY least0 hleast room ht some hh enough

end Joined

/-! ## The unit of the ages -/

/-- The age at which a unit entered, in units of `U`. -/
noncomputable def entryInUnit (x1 U : ℝ) : WithBot ℝ → WithBot ℝ
  | ⊥ => ⊥
  | (p : ℝ) => ((x1 + (p - x1) / U : ℝ) : WithBot ℝ)

/-- The row with its ages from `x1` in units of `U`. -/
noncomputable def OffsetRow.inUnit (x1 U : ℝ) (row : OffsetRow) : OffsetRow where
  seen := match row.seen with
    | .failedAt x => .failedAt (x1 + (x - x1) / U)
    | .running x => .running (x1 + (x - x1) / U)
    | .failedBy x => .failedBy (x1 + (x - x1) / U)
    | .failedBetween a b => .failedBetween (x1 + (a - x1) / U) (x1 + (b - x1) / U)
  l := entryInUnit x1 U row.l
  r := match row.r with
    | ⊤ => ⊤
    | (p : ℝ) => ((x1 + (p - x1) / U : ℝ) : WithTop ℝ)
  n := row.n

section Open

variable (L : Lifetime) (l : WithBot ℝ) (n : ℝ)

omit l n in
lemma open_bot : L.past ⊥ = 1 := rfl

omit l n in
lemma open_coe (p : ℝ) : L.past (p : WithBot ℝ) = L.sf p := rfl

omit L l n in
lemma entry_open (x1 U : ℝ) : entryInUnit x1 U ⊥ = ⊥ := rfl

omit L l n in
lemma entry_open_coe (x1 U p : ℝ) : entryInUnit x1 U (p : WithBot ℝ) = ((x1 + (p - x1) / U : ℝ) : WithBot ℝ) := rfl

lemma open_at (x : ℝ) : OffsetRow.logLik L ⟨.failedAt x, l, ⊤, n⟩ = n * (log (L.df x) - log (L.past l)) := by
  simp [OffsetRow.logLik, OffsetRow.seenChance, OffsetRow.windowChance, Lifetime.beyond]

lemma open_running (x : ℝ) : OffsetRow.logLik L ⟨.running x, l, ⊤, n⟩ = n * (log (L.sf x) - log (L.past l)) := by
  simp [OffsetRow.logLik, OffsetRow.seenChance, OffsetRow.windowChance, Lifetime.beyond]

lemma open_by (x : ℝ) : OffsetRow.logLik L ⟨.failedBy x, l, ⊤, n⟩ = n * (log (L.past l - L.sf x) - log (L.past l)) := by
  simp [OffsetRow.logLik, OffsetRow.seenChance, OffsetRow.windowChance, Lifetime.beyond]

lemma open_between (a b : ℝ) : OffsetRow.logLik L ⟨.failedBetween a b, l, ⊤, n⟩ = n * (log (L.sf a - L.sf b) - log (L.past l)) := by
  simp [OffsetRow.logLik, OffsetRow.seenChance, OffsetRow.windowChance, Lifetime.beyond]

end Open

section Law

variable {x1 U v alpha beta : ℝ} (hU : 0 < U) (ha : 0 < alpha) (hb : 0 < beta)
include hU ha hb

omit ha in
lemma unit_sf (t : ℝ) : (offsetWeibull (x1 - v / U) (alpha / U) beta).sf (x1 + (t - x1) / U) = (offsetWeibull (x1 - v) alpha beta).sf t := by
  have e : max (x1 + (t - x1) / U - (x1 - v / U)) 0 = max (t - (x1 - v)) 0 / U := by
    rw [show x1 + (t - x1) / U - (x1 - v / U) = (t - (x1 - v)) / U by ring, ← max_div_div_right hU.le, zero_div]
  rw [sf_less hb, sf_less hb, e]
  unfold surv
  rw [div_div_div_cancel_right₀ hU.ne']

lemma unit_df {x : ℝ} (hx : x1 - v < x) : 0 < (offsetWeibull (x1 - v) alpha beta).df x ∧
    (offsetWeibull (x1 - v / U) (alpha / U) beta).df (x1 + (x - x1) / U) = U * (offsetWeibull (x1 - v) alpha beta).df x := by
  have p : 0 < x - (x1 - v) := by linarith
  have e1 : x1 + (x - x1) / U - (x1 - v / U) = (x - (x1 - v)) / U := by ring
  have p1 : ¬ x1 + (x - x1) / U ≤ x1 - v / U := by
    have : 0 < x1 + (x - x1) / U - (x1 - v / U) := by rw [e1]; positivity
    linarith
  have a1 : (offsetWeibull (x1 - v) alpha beta).df x = dens alpha beta (x - (x1 - v)) := ite_eq_right (not_le.mpr hx)
  have a2 : (offsetWeibull (x1 - v / U) (alpha / U) beta).df (x1 + (x - x1) / U) = dens (alpha / U) beta ((x - (x1 - v)) / U) := by
    rw [← e1]; exact ite_eq_right p1
  refine ⟨by rw [a1]; exact dens_pos ha hb p, ?_⟩
  rw [a1, a2]
  unfold dens
  rw [div_div_div_cancel_right₀ hU.ne', div_div_eq_mul_div]
  ring

/-- What a row adds in the new unit. -/
lemma unit_row {row : OffsetRow} (hr : row.r = ⊤) (h1 : row.After (x1 - v)) :
    (row.inUnit x1 U).logLik (offsetWeibull (x1 - v / U) (alpha / U) beta) = row.logLik (offsetWeibull (x1 - v) alpha beta) + row.failed * log U := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : r = ⊤ := hr
  have past : (offsetWeibull (x1 - v / U) (alpha / U) beta).past (entryInUnit x1 U l) = (offsetWeibull (x1 - v) alpha beta).past l := by
    induction l with
    | bot => rw [entry_open, open_bot, open_bot]
    | coe l => rw [entry_open_coe, open_coe, open_coe, unit_sf hU hb]
  cases seen with
  | failedAt x =>
    obtain ⟨d, e⟩ := unit_df hU ha hb (WithTop.coe_lt_coe.mp h1)
    have e1 : OffsetRow.inUnit x1 U ⟨.failedAt x, l, ⊤, n⟩ = ⟨.failedAt (x1 + (x - x1) / U), entryInUnit x1 U l, ⊤, n⟩ := rfl
    rw [e1, open_at, open_at, e, past, log_mul hU.ne' d.ne']
    simp only [OffsetRow.failed]; ring
  | running x =>
    have e1 : OffsetRow.inUnit x1 U ⟨.running x, l, ⊤, n⟩ = ⟨.running (x1 + (x - x1) / U), entryInUnit x1 U l, ⊤, n⟩ := rfl
    rw [e1, open_running, open_running, unit_sf hU hb, past]
    simp only [OffsetRow.failed]; ring
  | failedBy x =>
    have e1 : OffsetRow.inUnit x1 U ⟨.failedBy x, l, ⊤, n⟩ = ⟨.failedBy (x1 + (x - x1) / U), entryInUnit x1 U l, ⊤, n⟩ := rfl
    rw [e1, open_by, open_by, unit_sf hU hb, past]
    simp only [OffsetRow.failed]; ring
  | failedBetween a b =>
    have e1 : OffsetRow.inUnit x1 U ⟨.failedBetween a b, l, ⊤, n⟩ = ⟨.failedBetween (x1 + (a - x1) / U) (x1 + (b - x1) / U), entryInUnit x1 U l, ⊤, n⟩ := rfl
    rw [e1, open_between, open_between, unit_sf hU hb, unit_sf hU hb, past]
    simp only [OffsetRow.failed]; ring

end Law

section Unit

variable {rows : List OffsetRow} {x1 U : ℝ} (H : OffsetData rows x1) (hU : 0 < U)
include H hU

/-- A Weibull with the offset and the scale in the new unit gives the same log-likelihood, but for the log of the unit for each failure at a known age. -/
theorem unit_logLik {v alpha beta : ℝ} (hv : 0 < v) (ha : 0 < alpha) (hb : 0 < beta) :
    offsetLogLik (rows.map (OffsetRow.inUnit x1 U)) (x1 - v / U) (alpha / U) beta = offsetLogLik rows (x1 - v) alpha beta + (rows.map OffsetRow.failed).sum * log U := by
  unfold offsetLogLik lawLogLik
  rw [List.map_map, ← List.sum_map_mul_right, ← List.sum_map_add]
  congr 1
  exact List.map_congr_left fun row hrow => unit_row hU ha hb (H.noEnd row hrow) (H.after (by linarith) row hrow)

/-- The rows in the new unit make sense where those in the old one do. -/
lemma unit_data : OffsetData (rows.map (OffsetRow.inUnit x1 U)) x1 := by
  have up : ∀ {p q : ℝ}, p ≤ q → x1 + (p - x1) / U ≤ x1 + (q - x1) / U := fun h => by gcongr
  have ups : ∀ {p q : ℝ}, p < q → x1 + (p - x1) / U < x1 + (q - x1) / U := fun h => by gcongr
  refine ⟨fun row' h' => ?_, fun row' h' => ?_, fun row' h' => ?_⟩ <;> obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp h' <;>
    have h := H.legal row hrow <;> have hr := H.noEnd row hrow <;> have h1 := H.first row hrow <;> obtain ⟨seen, l, r, n⟩ := row <;> obtain rfl : r = ⊤ := hr
  · refine ⟨h.1, ?_⟩
    have h := h.2
    cases seen with
    | failedAt x =>
      refine ⟨?_, le_top⟩
      induction l with
      | bot => exact WithBot.bot_lt_coe _
      | coe l => exact WithBot.coe_lt_coe.mpr (ups (WithBot.coe_lt_coe.mp h.1))
    | running x =>
      refine ⟨?_, WithTop.coe_lt_top _⟩
      induction l with
      | bot => exact bot_le
      | coe l => exact WithBot.coe_le_coe.mpr (up (WithBot.coe_le_coe.mp h.1))
    | failedBy x =>
      refine ⟨?_, le_top⟩
      induction l with
      | bot => exact WithBot.bot_lt_coe _
      | coe l => exact WithBot.coe_lt_coe.mpr (ups (WithBot.coe_lt_coe.mp h.1))
    | failedBetween a b =>
      refine ⟨?_, ups h.2.1, le_top⟩
      induction l with
      | bot => exact bot_le
      | coe l => exact WithBot.coe_le_coe.mpr (up (WithBot.coe_le_coe.mp h.1))
  · rfl
  · have zero : ∀ {x : ℝ}, (x1 : WithTop ℝ) ≤ x → (x1 : WithTop ℝ) ≤ ((x1 + (x - x1) / U : ℝ) : WithTop ℝ) := fun {x} hx => by
      have := div_nonneg (sub_nonneg.mpr (WithTop.coe_le_coe.mp hx)) hU.le
      exact WithTop.coe_le_coe.mpr (by linarith)
    cases seen with
    | failedAt x => exact zero h1
    | running x => exact le_top
    | failedBy x => exact zero h1
    | failedBetween a b => exact zero h1

/-- The best scale and shape at an offset, in the one unit and in the other. -/
lemma unit_best {v alpha beta : ℝ} (hv : 0 < v) : IsBestAt (rows.map (OffsetRow.inUnit x1 U)) (x1 - v / U) (alpha / U) beta ↔ IsBestAt rows (x1 - v) alpha beta := by
  constructor
  · rintro ⟨ha, hb, h⟩
    have ha : 0 < alpha := by have := mul_pos ha hU; rwa [div_mul_cancel₀ _ hU.ne'] at this
    refine ⟨ha, hb, fun a b ha' hb' => ?_⟩
    have := h (a / U) b (by positivity) hb'
    rw [unit_logLik H hU hv ha' hb', unit_logLik H hU hv ha hb] at this
    linarith
  · rintro ⟨ha, hb, h⟩
    refine ⟨by positivity, hb, fun a b ha' hb' => ?_⟩
    have := h (a * U) b (by positivity) hb'
    rw [show a = a * U / U by field_simp, unit_logLik H hU hv (by positivity) hb', unit_logLik H hU hv ha hb]
    linarith

/-- The profile in the new unit is that in the old one, but for a constant. -/
theorem unit_profile (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta) {s : ℝ} (hs : 0 < s) :
    offsetProfile (rows.map (OffsetRow.inUnit x1 U)) x1 s = offsetProfile rows x1 (s / U) + (rows.map OffsetRow.failed).sum * log U := by
  have p : 0 < s / U := by positivity
  obtain ⟨alpha, beta, h⟩ := best (x1 - 1 / (s / U)) (by have := one_div_pos.mpr p; linarith)
  have k := (unit_best H hU (one_div_pos.mpr p)).mpr h
  have e : 1 / (s / U) / U = 1 / s := by field_simp
  rw [e] at k
  rw [profile_is_best hs k, profile_is_best p h, ← unit_logLik H hU (one_div_pos.mpr p) h.1 h.2.1, e]

/-- So what rises or falls from `s0` on in the new unit does so from `s0 / U` on in the old one. -/
theorem unit_last (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta) {s0 : ℝ} (hs : 0 < s0) :
    (StrictMonoOn (offsetProfile (rows.map (OffsetRow.inUnit x1 U)) x1) (Ici s0) → StrictMonoOn (offsetProfile rows x1) (Ici (s0 / U))) ∧
      (StrictAntiOn (offsetProfile (rows.map (OffsetRow.inUnit x1 U)) x1) (Ici s0) → StrictAntiOn (offsetProfile rows x1) (Ici (s0 / U))) := by
  have key : ∀ s ∈ Ici (s0 / U), s * U ∈ Ici s0 ∧ offsetProfile (rows.map (OffsetRow.inUnit x1 U)) x1 (s * U) = offsetProfile rows x1 s + (rows.map OffsetRow.failed).sum * log U := fun s hsU => by
    have h : s0 ≤ s * U := by rw [← div_le_iff₀ hU]; exact hsU
    refine ⟨h, ?_⟩
    rw [unit_profile H hU best (hs.trans_le h), mul_div_cancel_right₀ _ hU.ne']
  constructor <;> intro h s hs' s' hs'' hss <;> obtain ⟨m1, e1⟩ := key s hs' <;> obtain ⟨m2, e2⟩ := key s' hs'' <;>
    have k := h m1 m2 (mul_lt_mul_of_pos_right hss hU) <;> simp only [e1, e2] at k <;> linarith

/-- **The number of peaks is the same in any unit of the ages.** -/
theorem unit_peaks : {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak (rows.map (OffsetRow.inUnit x1 U)) p.1 p.2.1 p.2.2}.encard =
    {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2}.encard := by
  set F : ℝ × ℝ × ℝ → ℝ × ℝ × ℝ := fun p => (x1 - (x1 - p.1) / U, p.2.1 / U, p.2.2) with hF
  set G : ℝ × ℝ × ℝ → ℝ × ℝ × ℝ := fun p => (x1 - (x1 - p.1) * U, p.2.1 * U, p.2.2) with hG
  have cF : Continuous F := by fun_prop
  have cG : Continuous G := by fun_prop
  have GF : ∀ p, G (F p) = p := fun p => by
    simp only [hF, hG]
    refine Prod.ext ?_ (Prod.ext ?_ rfl)
    · field_simp; ring
    · field_simp
  have FG : ∀ p, F (G p) = p := fun p => by
    simp only [hF, hG]
    refine Prod.ext ?_ (Prod.ext ?_ rfl)
    · field_simp; ring
    · field_simp
  have same : ∀ p : ℝ × ℝ × ℝ, p ∈ Weibulls x1 → offsetLogLik (rows.map (OffsetRow.inUnit x1 U)) (F p).1 (F p).2.1 (F p).2.2 =
      offsetLogLik rows p.1 p.2.1 p.2.2 + (rows.map OffsetRow.failed).sum * log U := fun p hp => by
    have := unit_logLik H hU (sub_pos.mpr hp.1) hp.2.1 hp.2.2
    rwa [sub_sub_cancel] at this
  have mF : ∀ p, F p ∈ Weibulls x1 ↔ p ∈ Weibulls x1 := fun p => by
    simp only [Weibulls, mem_ofPred_eq, hF, sub_lt_self_iff, div_pos_iff_of_pos_right hU, sub_pos]
  have peak : ∀ p ∈ Weibulls x1, IsOffsetPeak (rows.map (OffsetRow.inUnit x1 U)) (F p).1 (F p).2.1 (F p).2.2 ↔ IsOffsetPeak rows p.1 p.2.1 p.2.2 := fun p hp => by
    have hp' := (mF p).mpr hp
    constructor
    · rintro ⟨-, -, h⟩
      refine ⟨hp.2.1, hp.2.2, ?_⟩
      filter_upwards [(cF.tendsto p).eventually h, (isOpen_Weibulls x1).mem_nhds hp] with q h1 h2
      rw [same p hp, same q h2] at h1; linarith
    · rintro ⟨-, -, h⟩
      refine ⟨hp'.2.1, hp'.2.2, ?_⟩
      have t := cG.tendsto (F p)
      rw [GF] at t
      filter_upwards [t.eventually h, (isOpen_Weibulls x1).mem_nhds hp'] with q h1 h2
      have m : G q ∈ Weibulls x1 := (mF _).mp (by rw [FG]; exact h2)
      have e := same _ m
      rw [FG] at e
      rw [same p hp, e]; linarith
  have im : {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak (rows.map (OffsetRow.inUnit x1 U)) p.1 p.2.1 p.2.2} = F '' {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2} := by
    ext p
    constructor
    · rintro ⟨h1, h2⟩
      have m : F (G p) ∈ Weibulls x1 := by rw [FG]; exact ⟨h1, h2.1, h2.2.1⟩
      have m' := (mF _).mp m
      exact ⟨G p, ⟨m'.1, (peak _ m').mp (by rw [FG]; exact h2)⟩, FG p⟩
    · rintro ⟨q, ⟨h1, h2⟩, rfl⟩
      have m : q ∈ Weibulls x1 := ⟨h1, h2.1, h2.2.1⟩
      exact ⟨((mF q).mpr m).1, (peak q m).mpr h2⟩
  rw [im, (Function.LeftInverse.injective GF).encard_image]

end Unit

end Surpyval

#print axioms Surpyval.rises_next_to_failure
#print axioms Surpyval.best_shape_below
#print axioms Surpyval.rises_to_first_failure
#print axioms Surpyval.falls_next_to_first
#print axioms Surpyval.falls_to_first_found
#print axioms Surpyval.unit_last
#print axioms Surpyval.unit_peaks
