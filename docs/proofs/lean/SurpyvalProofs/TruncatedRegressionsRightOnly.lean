import SurpyvalProofs.TruncatedRegressionsLine
import SurpyvalProofs.ThreePeaks

/-!
# One sample, failures alone, each in the data because it came by some age

Corollary 7 of `docs/proofs/truncated_regressions.rst`, for the Weibull. `rareShape` is the shape `b*` that is the best where failures are rare without limit, and `rareSign` the sum that the page asks to be above 0.

* `right_only_best`: if no single age explains every row and `rareSign` is above 0 there is a best answer.
* `right_only_not_needed`: 20 units that failed at 9.5 and one at 5, all in the data because they failed by 10: `rareSign` is below 0, and there is a best answer.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {rows : List (PHRow 0)}

/-- A failure at a known age, watched from the start, in the data because it came by some age. -/
def RightOnly (rows : List (PHRow 0)) : Prop := ∀ r ∈ rows, r.row.l = 0 ∧ ∃ x y : ℝ, r.row.seen = .failedAt x ∧ r.row.r = (y : WithTop ℝ)

/-- The end of the window. -/
noncomputable def Row.lastAge (row : Row) : ℝ := row.r.untopD 1

/-- `b*` of the page. -/
noncomputable def rareShape (rows : List (PHRow 0)) : ℝ := (rows.map fun r => r.row.n).sum / (rows.map fun r => r.row.n * log (r.row.lastAge / r.row.aliveAt)).sum

/-- The sum of the page, at the shape `b`. -/
noncomputable def rareSign (rows : List (PHRow 0)) (b : ℝ) : ℝ := (rows.map fun r => r.row.n * (r.row.lastAge ^ b / 2 - r.row.aliveAt ^ b)).sum

lemma cum_from_zero {y b : ℝ} (hb : 0 < b) : cum 0 y b = y ^ b / b := by
  unfold cum; rw [ite_eq_right hb.ne', zero_rpow hb.ne', sub_zero]

/-- What one row is. -/
lemma right_only_row (h : ∀ r ∈ rows, r.row.Legal) (hk : RightOnly rows) {r : PHRow 0} (hr : r ∈ rows) :
    ∃ x y n : ℝ, r = ⟨⟨.failedAt x, 0, (y : WithTop ℝ), n⟩, 0⟩ ∧ 0 < x ∧ x ≤ y ∧ 0 < n := by
  obtain ⟨hl, x, y, hs, hy⟩ := hk r hr
  have hl0 := h r hr
  obtain ⟨⟨seen, l, r', n⟩, z⟩ := r
  simp only at hl hs hy
  subst hl hs hy
  obtain ⟨hn, -, h1, h2⟩ := hl0
  exact ⟨x, y, n, by rw [Subsingleton.elim z 0], h1, WithTop.coe_le_coe.1 h2, hn⟩

lemma right_only_rare {x y n b : ℝ} (hx : 0 < x) (hy : 0 < y) (hb : 0 < b) : Row.rare ⟨.failedAt x, 0, (y : WithTop ℝ), n⟩ b = n * (log b - b * log (y / x) - log x) := by
  simp only [Row.rare, Row.exact, Row.aliveAt, Row.goneBy, onEnd]
  rw [cum_from_zero hb, log_div (rpow_pos_of_pos hy b).ne' hb.ne', log_rpow hy, log_div hy.ne' hx.ne']; ring

/-- The limit where every failure is rare, at the shape `b`. -/
lemma right_only_allRare (h : ∀ r ∈ rows, r.row.Legal) (hk : RightOnly rows) {b : ℝ} (hb : 0 < b) :
    (rows.map fun r => r.row.rare b).sum = (rows.map fun r => r.row.n).sum * log b - b * (rows.map fun r => r.row.n * log (r.row.lastAge / r.row.aliveAt)).sum - (rows.map fun r => r.row.n * log r.row.aliveAt).sum := by
  have e : (rows.map fun r => r.row.rare b).sum = (rows.map fun r => r.row.n * log b + (r.row.n * log (r.row.lastAge / r.row.aliveAt) * -b + r.row.n * log r.row.aliveAt * -1)).sum := by
    refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
    obtain ⟨x, y, n, rfl, hx, hxy, hn⟩ := right_only_row h hk hr
    rw [right_only_rare hx (hx.trans_le hxy) hb]
    show _ = n * log b + (n * log (y / x) * -b + n * log x * -1)
    ring
  rw [e, List.sum_map_add, List.sum_map_add, List.sum_map_mul_right, List.sum_map_mul_right, List.sum_map_mul_right]; ring

lemma sum_pos_of {α : Type*} {l : List α} {F : α → ℝ} (h0 : ∀ a ∈ l, 0 ≤ F a) {a : α} (ha : a ∈ l) (hp : 0 < F a) : 0 < (l.map F).sum := by
  have := List.single_le_sum (l := l.map F) (by simpa using h0) (F a) (List.mem_map_of_mem ha)
  linarith

/-- No age explains every row: the windows leave room. -/
lemma right_only_room (h : ∀ r ∈ rows, r.row.Legal) (hk : RightOnly rows) (hr : ¬RuleExplains rows) :
    0 < (rows.map fun r => r.row.n * log (r.row.lastAge / r.row.aliveAt)).sum ∧ 0 < (rows.map fun r => r.row.n).sum := by
  classical
  have hroom : ∃ r ∈ rows, r.row.aliveAt < r.row.lastAge := by
    by_contra hn
    push Not at hn
    refine hr ⟨(rows.map fun r => |log r.row.aliveAt|).sum, 0, fun r hr => ?_⟩
    have hle := List.single_le_sum (l := rows.map fun r => |log r.row.aliveAt|) (by simp only [List.mem_map]; rintro _ ⟨r, -, rfl⟩; exact abs_nonneg _) _ (List.mem_map_of_mem hr)
    have hnr := hn r hr
    obtain ⟨x, y, n, rfl, hx, hxy, hn⟩ := right_only_row h hk hr
    refine ⟨?_, fun hlt => absurd (WithTop.coe_lt_coe.1 hlt) (not_lt.2 hnr)⟩
    have hle : |log x| ≤ _ := hle
    rw [zero_dotProduct, add_zero]
    calc x = exp (log x) := (exp_log hx).symm
      _ ≤ _ := exp_le_exp.2 ((le_abs_self _).trans hle)
  obtain ⟨r0, m0, hlt⟩ := hroom
  constructor
  · refine sum_pos_of (F := fun r : PHRow 0 => r.row.n * log (r.row.lastAge / r.row.aliveAt)) (fun r hr => ?_) m0 ?_
    · obtain ⟨x, y, n, rfl, hx, hxy, hn⟩ := right_only_row h hk hr
      exact mul_nonneg hn.le (log_nonneg ((one_le_div hx).2 hxy))
    · obtain ⟨x, y, n, rfl, hx, hxy, hn⟩ := right_only_row h hk m0
      exact mul_pos hn (log_pos ((one_lt_div hx).2 hlt))
  · exact sum_pos_of (F := fun r : PHRow 0 => r.row.n) (fun r hr => (h r hr).1.le) m0 (h r0 m0).1

/-- In such data there is a best answer exactly if some law reaches every law whose failures are rare without limit. -/
theorem right_only_best_iff (h : ∀ r ∈ rows, r.row.Legal) (hk : RightOnly rows) (hr : ¬RuleExplains rows) :
    (∃ a b g, IsPHBest rows a b g) ↔ ∃ a b g, 0 < a ∧ 0 < b ∧ ∀ b', 0 < b' → (rows.map fun r => r.row.rare b').sum ≤ phLogLik rows a b g := by
  have at0 : ∀ (r : PHRow 0) (k : ℝ × (Fin 0 → ℝ)), atRow r k = k.1 := fun r k => by simp [atRow]
  have hne : ∃ r, r ∈ rows := by
    by_contra hn; push Not at hn
    exact hr ⟨0, 0, fun r hr => absurd hr (hn r)⟩
  obtain ⟨r0, m0⟩ := hne
  have hrank : FullRank rows := fun c kappa hc => by
    obtain ⟨x, y, n, rfl, hx, hxy, hn⟩ := right_only_row h hk m0
    have := hc _ m0 trivial
    simp only [dotProduct_zero, add_zero] at this
    exact ⟨this, Subsingleton.elim _ _⟩
  have inside : ∀ r ∈ rows, r.row.StartsInside ∧ ¬r.row.EndsOpen := fun r hr => by
    obtain ⟨x, y, n, rfl, hx, hxy, hn⟩ := right_only_row h hk hr
    exact ⟨hx, fun h => WithTop.coe_ne_top h.2⟩
  have lim : ∀ (kappa k : ℝ × (Fin 0 → ℝ)) (b : ℝ), kappa.1 < 0 → rareLimit rows kappa k b = (rows.map fun r => r.row.rare b).sum := fun kappa k b hk => by
    unfold rareLimit
    refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
    rw [at0, ite_eq_right hk.ne, ite_eq_left hk]
  rw [ph_best_iff_reaches_every_limit h hrank]
  constructor
  · rintro ⟨-, a, b, g, ha, hb, hup⟩
    refine ⟨a, b, g, ha, hb, fun b' hb' => ?_⟩
    rw [← lim (-1, 0) (0, 0) b' (by norm_num)]
    refine hup _ (Or.inl ⟨(-1, 0), (0, 0), b', hb', ⟨fun r _ _ => by rw [at0]; norm_num, fun r hr ho => absurd ho (inside r hr).2, r0, m0, by rw [at0]; norm_num⟩, rfl⟩)
  · rintro ⟨a, b, g, ha, hb, hup⟩
    refine ⟨fun h => absurd h hr, a, b, g, ha, hb, ?_⟩
    rintro v (⟨kappa, k, b', hb', ⟨w1, -, r1, m1, w3⟩, rfl⟩ | ⟨theta, k, hw, -⟩ | ⟨gamma, k, hw, -⟩)
    · rw [at0] at w3
      have := w1 r1 m1 (inside r1 m1).1
      rw [at0] at this
      rw [lim _ _ _ (lt_of_le_of_ne this w3)]; exact hup b' hb'
    · have k1 := ((hw r0 m0).1 (inside r0 m0).1 (hk r0 m0).1).1
      obtain ⟨-, x, y, -, hy⟩ := hk r0 m0
      rw [hy] at k1; exact absurd k1 WithTop.coe_ne_top
    · exact absurd ⟨gamma.1, gamma.2, hw⟩ hr

/-- **Corollary 7** of truncated_regressions.rst: every row a failure at a known age, watched from the start and in the data because it came by the end of its window, and no single age explains every row. If the sum of
the page is above 0 at `b*` there is a best answer. -/
theorem right_only_best (h : ∀ r ∈ rows, r.row.Legal) (hk : RightOnly rows) (hr : ¬RuleExplains rows) (hG : 0 < rareSign rows (rareShape rows)) : ∃ a b g, IsPHBest rows a b g := by
  obtain ⟨hD, hN⟩ := right_only_room h hk hr
  set D := (rows.map fun r => r.row.n * log (r.row.lastAge / r.row.aliveAt)).sum with hDdef
  set N := (rows.map fun r => r.row.n).sum with hNdef
  set b := rareShape rows with hbdef
  have hbe : b = N / D := rfl
  have hb : 0 < b := div_pos hN hD
  rw [right_only_best_iff h hk hr]
  -- `b*` is the best shape where every failure is rare
  have peak : ∀ b', 0 < b' → (rows.map fun r => r.row.rare b').sum ≤ (rows.map fun r => r.row.rare b).sum := fun b' hb' => by
    rw [right_only_allRare h hk hb', right_only_allRare h hk hb]
    have k := log_le_sub_one_of_pos (div_pos hb' hb)
    rw [log_div hb'.ne' hb.ne'] at k
    have k2 := mul_le_mul_of_nonneg_left k hN.le
    have e1 : N * (b' / b) = b' * D := by rw [hbe]; field_simp
    have e2 : b * D = N := by rw [hbe]; field_simp
    rw [← hDdef, ← hNdef]
    linarith
  -- from there the likelihood rises
  have pos : ∀ᶠ lam : ℝ in 𝓝[>] 0, 0 < lam := self_mem_nhdsWithin
  have lim : Tendsto (fun lam => (rows.map fun r => (r.row.adds b (b * lam) - r.row.rare b) * (1 / lam)).sum) (𝓝[>] 0) (𝓝 (rows.map fun r => r.row.n * (r.row.lastAge ^ b / 2 - r.row.aliveAt ^ b)).sum) := by
    refine tendsto_list_sum rows fun r hr => ?_
    obtain ⟨x, y, n, rfl, hx, hxy, hn⟩ := right_only_row h hk hr
    have k := rare_slope (h _ hr) (fun h => WithTop.coe_ne_top h.2) hb
    have e : Row.middles ⟨.failedAt x, 0, (y : WithTop ℝ), n⟩ b = n * (y ^ b / 2 - x ^ b) := by
      show n * ((y ^ b + (0 : ℝ) ^ b) / 2 - (x ^ b + x ^ b) / 2) = _
      rw [zero_rpow hb.ne']; ring
    simp only at k
    rw [e] at k
    refine k.congr fun lam => ?_
    simp only; ring
  obtain ⟨lam, h1, h2⟩ := ((lim.eventually_const_lt hG).and pos).exists
  rw [List.sum_map_mul_right] at h1
  have h1 := (mul_pos_iff_of_pos_right (by positivity)).1 h1
  have split : (rows.map fun r => r.row.adds b (b * lam) - r.row.rare b).sum = (rows.map fun r => r.row.adds b (b * lam)).sum - (rows.map fun r => r.row.rare b).sum := by
    rw [eq_sub_iff_add_eq, ← List.sum_map_add]
    exact congrArg List.sum (List.map_congr_left fun r _ => by ring)
  refine ⟨scaleOf (b, log (b * lam)), b, 0, scaleOf_pos (p := (b, log (b * lam))) hb, hb, fun b' hb' => (peak b' hb').trans ?_⟩
  rw [phLogLik_eq_adds h (e := (b, log (b * lam), 0)) hb]
  have e : allAdds rows (b, log (b * lam), 0) = (rows.map fun r => r.row.adds b (b * lam)).sum := by
    unfold allAdds
    refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
    have : atRow r (log (b * lam), 0) = log (b * lam) := by simp [atRow]
    rw [this, exp_log (mul_pos hb h2)]
  rw [e]; linarith

/-! ## It is not needed -/

/-- 20 units failed at 9.5 and one at 5, all in the data because they failed by 10. -/
noncomputable def byTen : List (PHRow 0) := [⟨⟨.failedAt 9.5, 0, ((10 : ℝ) : WithTop ℝ), 20⟩, 0⟩, ⟨⟨.failedAt 5, 0, ((10 : ℝ) : WithTop ℝ), 1⟩, 0⟩]

lemma byTen_legal : (∀ r ∈ byTen, r.row.Legal) ∧ RightOnly byTen := by
  constructor <;> intro r hr <;> simp only [byTen, List.mem_cons, List.not_mem_nil, or_false] at hr <;> rcases hr with rfl | rfl
  · exact ⟨by norm_num, le_rfl, by norm_num, WithTop.coe_le_coe.2 (by norm_num)⟩
  · exact ⟨by norm_num, le_rfl, by norm_num, WithTop.coe_le_coe.2 (by norm_num)⟩
  · exact ⟨rfl, _, _, rfl, rfl⟩
  · exact ⟨rfl, _, _, rfl, rfl⟩

lemma byTen_no_rule : ¬RuleExplains byTen := by
  rintro ⟨c, kappa, h⟩
  have h1 := h ⟨⟨.failedAt 9.5, 0, ((10 : ℝ) : WithTop ℝ), 20⟩, 0⟩ (by simp [byTen])
  have h2 := h ⟨⟨.failedAt 5, 0, ((10 : ℝ) : WithTop ℝ), 1⟩, 0⟩ (by simp [byTen])
  have h1 := h1.1
  have h2 := h2.2 (WithTop.coe_lt_coe.2 (by norm_num))
  simp only at h1 h2
  linarith

/-- **Corollary 7**, "it is not needed": the sum is below 0, and there is a best answer. -/
theorem right_only_not_needed : rareSign byTen (rareShape byTen) < 0 ∧ ∃ a b g, IsPHBest byTen a b g := by
  have shape : rareShape byTen = 21 / (20 * log (10 / 9.5) + log (10 / 5)) := by
    simp only [rareShape, byTen, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Row.lastAge, Row.aliveAt, WithTop.untopD_coe]; norm_num
  have d : (1.71705 : ℝ) < 20 * log (10 / 9.5) + log (10 / 5) := by dyadic_interval [prec := 60]
  constructor
  · set b := rareShape byTen with hb
    have b1 : b < 12.2304 := by rw [shape, div_lt_iff₀ (by linarith)]; linarith
    have b0 : 0 < b := by rw [shape]; exact div_pos (by norm_num) (by linarith)
    simp only [rareSign, byTen, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Row.lastAge, Row.aliveAt, WithTop.untopD_coe]
    have p10 : (0 : ℝ) < 10 ^ b := rpow_pos_of_pos (by norm_num) b
    have p5 : (0 : ℝ) < 5 ^ b := rpow_pos_of_pos (by norm_num) b
    have e : (9.5 : ℝ) ^ b = 10 ^ b * 0.95 ^ b := by rw [← mul_rpow (by norm_num) (by norm_num)]; norm_num
    have low : (0.53 : ℝ) < 0.95 ^ b := by
      have h1 : (0.95 : ℝ) ^ (12.2304 : ℝ) ≤ 0.95 ^ b := rpow_le_rpow_of_exponent_ge (by norm_num) (by norm_num) b1.le
      have h2 : (0.53 : ℝ) < 0.95 ^ (12.2304 : ℝ) := by rw [power_eq (by norm_num)]; dyadic_interval [prec := 60]
      linarith
    rw [e]
    nlinarith
  · obtain ⟨hl, hk⟩ := byTen_legal
    rw [right_only_best_iff hl hk byTen_no_rule]
    refine ⟨scaleOf (30, log 150 - 30 * log 10), 30, 0, scaleOf_pos (p := (30, log 150 - 30 * log 10)) (by norm_num), by norm_num, fun b hb => ?_⟩
    rw [right_only_allRare hl hk hb, phLogLik_eq_adds hl (e := (30, log 150 - 30 * log 10, 0)) (by norm_num)]
    have k1 := log_le_sub_one_of_pos (show 0 < b / 12.2304 by positivity)
    rw [log_div hb.ne' (by norm_num)] at k1
    have member : 32.2 - (20 * log 9.5 + log 5) ≤ allAdds byTen (30, log 150 - 30 * log 10, 0) := by
      have k : ∀ r : PHRow 0, atRow r (log 150 - 30 * log 10, 0) = log 150 - 30 * log 10 := fun r => by simp [atRow]
      have e1 : ∀ x : ℝ, 0 < x → exp (log 150 - 30 * log 10) * (x ^ (30 : ℝ) / 30) = 5 * exp (30 * (log x - log 10)) := fun x hx => by
        rw [exp_sub, exp_log (by norm_num), power_eq hx, mul_sub, exp_sub]; ring
      simp only [allAdds, byTen, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, k, Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd, cum_from_zero (show (0 : ℝ) < 30 by norm_num), log_exp]
      rw [e1 9.5 (by norm_num), e1 5 (by norm_num), e1 10 (by norm_num)]
      have : (32.2 : ℝ) ≤ 20 * (log 150 - 30 * log 10 + 30 * log 9.5 - 5 * exp (30 * (log 9.5 - log 10)) - log (1 - exp (-(5 * exp (30 * (log 10 - log 10)))))) +
        (log 150 - 30 * log 10 + 30 * log 5 - 5 * exp (30 * (log 5 - log 10)) - log (1 - exp (-(5 * exp (30 * (log 10 - log 10)))))) := by
        rw [sub_self, mul_zero, exp_zero]
        dyadic_interval [prec := 100]
      linarith
    refine le_trans ?_ member
    simp only [byTen, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Row.lastAge, Row.aliveAt, WithTop.untopD_coe]
    have n : 21 * log 12.2304 ≤ 52.6 := by dyadic_interval [prec := 60]
    have k2 := mul_lt_mul_of_pos_left d hb
    have k3 : 21 * (b / 12.2304) ≤ b * 1.71705 := by
      have : 21 * (b / 12.2304) = b * (21 / 12.2304) := by ring
      rw [this]; exact mul_le_mul_of_nonneg_left (by norm_num) hb.le
    generalize log (10 / 9.5) = A at *
    generalize log (10 / 5) = B at *
    generalize b / 12.2304 = c at *
    have k4 : b * (20 * A + (1 * B + 0)) = b * (20 * A + B) := by ring
    rw [k4]
    generalize b * (20 * A + B) = E at *
    linarith

#print axioms right_only_best
#print axioms right_only_not_needed

end Surpyval
