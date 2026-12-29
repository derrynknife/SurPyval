import SurpyvalProofs.OffsetsMixturesLogNormal
import SurpyvalProofs.FirstPageMembers
import SurpyvalProofs.OffsetBoundsFloors

/-!
# Bounds of a model with an offset: the rows (`docs/proofs/offset_bounds.rst`, "One number is left", Lemmas 1 and 2)

The likelihood is `total` of `OffsetsMixturesOffsetRows.lean`: `L` of the page is `loss`. There `z = b log (x - γ) - a`, so the page's `a` is minus this one, and the
location is `m = a / b`. `x₁` is the first failure, and the offset is below it.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetBoundsRows

open FirstPageMembers (smallest logistic normal)
open FirstPageLaw FirstPageRows OffsetsMixturesNoBest OffsetsMixturesOffsetRows OffsetsMixturesLogNormal

variable (L : Law)

/-- `L` of the page: minus the log-likelihood. -/
noncomputable abbrev loss (rows : List OffRow) (γ : ℝ) (p : ℝ × ℝ) : ℝ := -OffsetsMixturesOffsetRows.total L rows γ p

/-- The standard value at the time `x`. -/
noncomputable def std (x γ : ℝ) (p : ℝ × ℝ) : ℝ := p.2 * log (x - γ) - p.1

/-- A sum over the failures at a known time, with their counts. -/
noncomputable def overFails (rows : List OffRow) (f : ℝ → ℝ) : ℝ :=
  (rows.map fun r => match r.seen with | .failedAt x => r.n * f x | _ => 0).sum

/-- `N` of the page. -/
noncomputable def count (rows : List OffRow) : ℝ := overFails rows fun _ => 1

variable {L} {rows : List OffRow} {x₁ γ : ℝ}

lemma count_nonneg (hr : ∀ r ∈ rows, r.Fits x₁) : 0 ≤ count rows := by
  refine List.sum_nonneg fun y hy => ?_
  obtain ⟨r, h, rfl⟩ := List.mem_map.1 hy
  have := (hr r h).1
  split <;> simp [this.le]

lemma overFails_const (c : ℝ) : overFails rows (fun _ => c) = count rows * c := by
  simp only [count, overFails, ← List.sum_map_mul_right]
  congr 1
  refine List.map_congr_left fun r _ => ?_
  split <;> simp

/-- The rows that did not fail at a known time add 0 or more to `L`, so `L` is no less than what the failures at a known time have as a floor. -/
lemma floor_over_fails (hr : ∀ r ∈ rows, r.Fits x₁) (hγ : γ < x₁) {p : ℝ × ℝ} (hp : p ∈ half) {f : ℝ → ℝ}
    (hf : ∀ x, x₁ ≤ x → f x ≤ log (x - γ) - log p.2 - L.h (std x γ p)) : overFails rows f ≤ loss L rows γ p := by
  have e : loss L rows γ p = (rows.map fun r => -rowVal L r γ p).sum := by
    rw [loss, OffsetsMixturesOffsetRows.total, ← neg_one_mul, ← List.sum_map_mul_left]
    exact congrArg List.sum (List.map_congr_left fun r _ => neg_one_mul _)
  rw [e]
  refine List.sum_le_sum fun r h => ?_
  obtain ⟨hn, hfit⟩ := hr r h
  obtain ⟨seen, n⟩ := r
  have hn : 0 < n := hn
  have chance : ∀ {c : ℝ}, 0 < c → c ≤ 1 → 0 ≤ -(n * log c) := fun h1 h2 => by
    have := mul_nonneg hn.le (neg_nonneg.2 (log_nonpos h1.le h2)); linarith
  cases seen with
  | failedAt x =>
    have h1 := mul_le_mul_of_nonneg_left (hf x hfit) hn.le
    simp only [rowVal, std] at h1 ⊢; linarith
  | running x =>
    have h2 : 0 ≤ byAge L (x - γ) p := by unfold byAge; split_ifs; exacts [le_rfl, (L.F_pos _).le]
    exact chance (sub_pos.2 (byAge_lt_one L _ _)) (by linarith)
  | failedBy x =>
    have : x₁ < x := hfit
    exact chance (byAge_pos L (by linarith) p) (byAge_lt_one L _ _).le
  | failedBetween u v =>
    have h1 : u < v ∧ x₁ < v := hfit
    refine chance (sub_pos.2 (byAge_lt L (by linarith [h1.1]) (by linarith [h1.2]) hp)) ?_
    have h2 : 0 ≤ byAge L (u - γ) p := by unfold byAge; split_ifs; exacts [le_rfl, (L.F_pos _).le]
    linarith [byAge_lt_one L (v - γ) p]

/-- "Units still running that the offset is near or past are left out, which only lowers the floor". -/
theorem running_left_out {x n : ℝ} (hn : 0 ≤ n) (p : ℝ × ℝ) : 0 ≤ -rowVal L ⟨.running x, n⟩ γ p := by
  have h1 : 0 ≤ byAge L (x - γ) p := by unfold byAge; split_ifs; exacts [le_rfl, (L.F_pos _).le]
  have h2 := log_nonpos (sub_pos.2 (byAge_lt_one L (x - γ) p)).le (by linarith)
  show 0 ≤ -(n * log (1 - byAge L (x - γ) p))
  have := mul_nonneg hn (neg_nonneg.2 h2); linarith

/-! ## One number is left -/

/-- **One number is left**, after Proposition 1 of offset_bounds.rst: at one offset, with the standard value at `t` held at `z`, with the location held at `m`, and with the shape held at
`b`, `L` is convex in the number that is left, and the members are those of the line. -/
theorem one_number_left (hr : ∀ r ∈ rows, r.Fits x₁) (hγ : γ < x₁) :
    (∀ t z, ConvexOn ℝ (Ioi 0) (fun b => loss L rows γ (b * log (t - γ) - z, b)) ∧
      ∀ p ∈ half, std t γ p = z ↔ p = (p.2 * log (t - γ) - z, p.2)) ∧
    (∀ m, ConvexOn ℝ (Ioi 0) (fun b => loss L rows γ (b * m, b)) ∧ ∀ p ∈ half, p.1 / p.2 = m ↔ p = (p.2 * m, p.2)) ∧
    ∀ b, 0 < b → ConvexOn ℝ univ fun a => loss L rows γ (a, b) := by
  have conc := (total_concave L hr hγ).neg
  have line : ∀ c d : ℝ, ConvexOn ℝ (Ioi 0) fun b : ℝ => loss L rows γ (b * c - d, b) := fun c d => by
    refine ⟨convex_Ioi 0, fun b hb b' hb' s t hs ht hst => ?_⟩
    have := conc.2 (x := (b * c - d, b)) hb (y := (b' * c - d, b')) hb' hs ht hst
    have e : s • ((b * c - d, b) : ℝ × ℝ) + t • ((b' * c - d, b') : ℝ × ℝ) = ((s * b + t * b') * c - d, s * b + t * b') := by
      refine Prod.ext ?_ rfl
      show s * (b * c - d) + t * (b' * c - d) = _
      linear_combination (-d) * hst
    rw [e] at this; exact this
  refine ⟨fun t z => ⟨line _ _, fun p _ => ?_⟩, fun m => ⟨by simpa using line m 0, fun p hp => ?_⟩, fun b hb => ⟨convex_univ, fun a _ a' _ s t hs ht hst => ?_⟩⟩
  · constructor
    · intro h; refine Prod.ext ?_ rfl
      show p.1 = p.2 * log (t - γ) - z; rw [← h, std]; ring
    · intro h
      have := congrArg Prod.fst h
      simp only at this
      rw [std, this]; ring
  · have hb : p.2 ≠ 0 := (show 0 < p.2 from hp).ne'
    constructor
    · intro h; refine Prod.ext ?_ rfl
      show p.1 = p.2 * m; rw [← h]; field_simp
    · intro h
      have := congrArg Prod.fst h
      simp only at this
      rw [this]; field_simp
  · have := conc.2 (x := (a, b)) hb (y := (a', b)) hb hs ht hst
    have e : s • ((a, b) : ℝ × ℝ) + t • ((a', b) : ℝ × ℝ) = (s * a + t * a', b) := by
      refine Prod.ext rfl ?_
      show s * b + t * b = b
      rw [← add_mul, hst, one_mul]
    rw [e] at this; exact this

/-- **One number is left**: the time by which the share `F w` has failed is `t` exactly for the members whose standard value at `t` is `w`, and that time is after the offset. -/
theorem quantile_held {t w : ℝ} (p : ℝ × ℝ) : byAge L (t - γ) p = L.F w ↔ γ < t ∧ std t γ p = w := by
  rw [byAge]
  split_ifs with h
  · exact ⟨fun e => absurd e.symm (L.F_pos w).ne', fun e => absurd e.1 (by linarith)⟩
  · exact ⟨fun e => ⟨by linarith, L.F_mono.injective e⟩, fun e => by rw [← e.2, std]⟩

/-! ## Lemma 1 -/

/-- **Lemma 1** of offset_bounds.rst, the shape held at `b`: with `log sup f₀ ≤ M`, `L ≥ N (v - log b - M)`, `v` the log of the gap. -/
theorem far_shape_held (hr : ∀ r ∈ rows, r.Fits x₁) (hγ : γ < x₁) {p : ℝ × ℝ} (hp : p ∈ half) {M : ℝ} (hM : ∀ w, L.h w ≤ M) :
    count rows * (log (x₁ - γ) - log p.2 - M) ≤ loss L rows γ p := by
  rw [← overFails_const]
  refine floor_over_fails hr hγ hp fun x hx => ?_
  have := log_le_log (show 0 < x₁ - γ by linarith) (show x₁ - γ ≤ x - γ by linarith)
  linarith [hM (std x γ p)]

/-- **Lemma 1** of offset_bounds.rst, the location held at `m < v`: with `log sup_{w > 0} w f₀(w) ≤ M` and `f₀` falling from 0 on, `L ≥ N (v + log (v - m) - M)`. -/
theorem far_location_held (hr : ∀ r ∈ rows, r.Fits x₁) (hγ : γ < x₁) {b m : ℝ} (hb : 0 < b) (hm : m < log (x₁ - γ)) (hfall : AntitoneOn L.h (Ici 0))
    {M : ℝ} (hM : ∀ w, 0 < w → log w + L.h w ≤ M) : count rows * (log (x₁ - γ) + log (log (x₁ - γ) - m) - M) ≤ loss L rows γ (b * m, b) := by
  rw [← overFails_const]
  refine floor_over_fails hr hγ (show ((b * m, b) : ℝ × ℝ) ∈ half from hb) fun x hx => ?_
  have h1 := log_le_log (show 0 < x₁ - γ by linarith) (show x₁ - γ ≤ x - γ by linarith)
  have h2 : 0 < log (x₁ - γ) - m := by linarith
  set w := b * (log (x₁ - γ) - m)
  have hw : 0 < w := mul_pos hb h2
  have h3 : w ≤ std x γ (b * m, b) := by
    show _ ≤ b * log (x - γ) - b * m
    simp only [w]; nlinarith
  have h4 := hfall (Set.mem_Ici.2 hw.le) (Set.mem_Ici.2 (hw.le.trans h3)) h3
  have h5 := hM w hw
  have h6 : log w = log b + log (log (x₁ - γ) - m) := log_mul hb.ne' h2.ne'
  show _ ≤ log (x - γ) - log b - L.h (std x γ (b * m, b))
  linarith

/-- **Lemma 1** of offset_bounds.rst, "Both rise with `v`". -/
theorem far_both_rise {N b m M v v' : ℝ} (hN : 0 ≤ N) (hle : v ≤ v') : N * (v - log b - M) ≤ N * (v' - log b - M) ∧
    (m < v → N * (v + log (v - m) - M) ≤ N * (v' + log (v' - m) - M)) :=
  ⟨mul_le_mul_of_nonneg_left (by linarith) hN, fun hm => mul_le_mul_of_nonneg_left (by
    have := log_le_log (sub_pos.2 hm) (show v - m ≤ v' - m by linarith); linarith) hN⟩

/-- After **Lemma 1** of offset_bounds.rst: the two numbers of the code, `e ^ (-0.9)` for `sup f₀` and `e ^ (-1.38)` for `sup w f₀(w)`, are no less than those of the three laws, whose densities fall
from 0 on. -/
theorem far_numbers : (∀ w, smallest.h w ≤ -0.9 ∧ logistic.h w ≤ -0.9 ∧ normal.h w ≤ -0.9) ∧
    (∀ w, 0 < w → log w + smallest.h w ≤ -1.38 ∧ log w + logistic.h w ≤ -1.38 ∧ log w + normal.h w ≤ -1.38) ∧
    AntitoneOn smallest.h (Ici 0) ∧ AntitoneOn logistic.h (Ici 0) ∧ AntitoneOn normal.h (Ici 0) := by
  have l2 := log_two_gt_d9
  -- `log √(2 π) ≥ 0.9`, as `2 π ≥ 6.28 ≥ e ^ 1.8`
  have hpi : 0.91 ≤ log √(2 * π) := by
    rw [log_sqrt (by positivity)]
    have h1 : (6.28 : ℝ) ≤ 2 * π := by have := pi_gt_d2; linarith
    have h2 : (1.82 : ℝ) ≤ log 6.28 := by
      rw [le_log_iff_exp_le (by norm_num)]
      have h3 : exp (1.82 : ℝ) = exp 1 * exp 0.82 := by rw [← exp_add]; norm_num
      have h4 := exp_one_lt_d9
      have h5 : exp (0.82 : ℝ) ≤ 2.28 := by
        have := exp_bound' (x := (0.82 : ℝ)) (by norm_num) (by norm_num) (n := 5) (by norm_num)
        refine this.trans ?_
        norm_num [Finset.sum_range_succ, Nat.factorial]
      rw [h3]
      nlinarith [exp_pos (0.82 : ℝ), exp_pos (1 : ℝ)]
    have := log_le_log (by norm_num) h1
    linarith
  have cosh_low : ∀ w : ℝ, 2 + w ^ 2 ≤ exp w + exp (-w) := fun w => by
    have h1 : (w / 2) ^ 2 ≤ sinh (w / 2) ^ 2 := by
      rcases le_total 0 (w / 2) with h | h
      · exact pow_le_pow_left₀ h (self_le_sinh_iff.2 h) 2
      · have := pow_le_pow_left₀ (neg_nonneg.2 h) (self_le_sinh_iff.2 (neg_nonneg.2 h)) 2
        rw [sinh_neg, neg_sq, neg_sq] at this; exact this
    have h2 : (4 : ℝ) * sinh (w / 2) ^ 2 = exp w + exp (-w) - 2 := by
      have e1 : exp w = exp (w / 2) * exp (w / 2) := by rw [← exp_add]; congr 1; ring
      have e2 : exp (-w) = exp (-(w / 2)) * exp (-(w / 2)) := by rw [← exp_add]; congr 1; ring
      have e3 : exp (w / 2) * exp (-(w / 2)) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
      rw [sinh_eq, e1, e2]; linear_combination (-2) * e3
    nlinarith
  -- a logistic density is `1 / (2 + e ^ w + e ^ (-w))`
  have hlog : ∀ w, logistic.h w = -log (2 + exp w + exp (-w)) := fun w => by
    have h1 : 0 < 1 + exp w := by positivity
    have h2 : 2 + exp w + exp (-w) = (1 + exp w) ^ 2 / exp w := by rw [exp_neg]; field_simp; ring
    show w - 2 * log (1 + exp w) = _
    rw [h2, log_div (by positivity) (exp_pos w).ne', log_exp, Real.log_pow]; push_cast; ring
  refine ⟨fun w => ⟨?_, ?_, ?_⟩, fun w hw => ⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩
  · show w - exp w ≤ _; linarith [add_one_le_exp w]
  · rw [hlog]
    have := log_le_log (by norm_num) (show (4 : ℝ) ≤ 2 + exp w + exp (-w) by nlinarith [cosh_low w, sq_nonneg w])
    have h4 : log (4 : ℝ) = 2 * log 2 := by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]; norm_num
    linarith
  · show -w ^ 2 / 2 - log √(2 * π) ≤ _; nlinarith [sq_nonneg w]
  · show log w + (w - exp w) ≤ _
    have h1 := log_le_sub_one_of_pos hw
    have h2 : 2 + 2 * (w - log 2) ≤ exp w := by
      have := add_one_le_exp (w - log 2)
      rw [exp_sub, exp_log (by norm_num), le_div_iff₀ (by norm_num)] at this
      linarith
    have := log_two_lt_d9
    linarith
  · rw [hlog]
    -- `w ≤ (2 + e ^ w + e ^ (-w)) / 4`
    have h1 : w ≤ (2 + exp w + exp (-w)) / 4 := by nlinarith [cosh_low w, sq_nonneg (w - 2)]
    have h2 := log_le_log hw h1
    rw [log_div (by positivity) (by norm_num)] at h2
    have h4 : log (4 : ℝ) = 2 * log 2 := by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]; norm_num
    linarith
  · show log w + (-w ^ 2 / 2 - log √(2 * π)) ≤ _
    have h1 := log_le_sub_one_of_pos (show 0 < w ^ 2 by positivity)
    rw [Real.log_pow] at h1; push_cast at h1
    linarith
  · refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0) smallest.continuous_h.continuousOn (fun w _ => (smallest.slope w).hasDerivWithinAt) fun w hw => ?_
    rw [interior_Ici] at hw
    show 1 - exp w ≤ 0
    linarith [add_one_le_exp w, show (0 : ℝ) < w from hw]
  · refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0) logistic.continuous_h.continuousOn (fun w _ => (logistic.slope w).hasDerivWithinAt) fun w hw => ?_
    rw [interior_Ici] at hw
    show 1 - 2 * (exp w / (1 + exp w)) ≤ 0
    have h1 : 1 ≤ exp w := one_le_exp (le_of_lt hw)
    have h2 : 1 / 2 ≤ exp w / (1 + exp w) := by rw [div_le_div_iff₀ (by norm_num) (by positivity)]; linarith
    linarith
  · refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0) normal.continuous_h.continuousOn (fun w _ => (normal.slope w).hasDerivWithinAt) fun w hw => ?_
    rw [interior_Ici] at hw
    exact neg_nonpos.2 (le_of_lt hw)

/-! ## Lemma 2 -/

/-- **Lemma 2** of offset_bounds.rst: the standard value at `t < x₁` held at `z`, an offset within `ε` below `t`, whatever `b`: with `κ` no more than `-log c - log f₀(z + c)` for every
`c > 0`, `L ≥ ∑ n (log (x - t) + log log ((x - t) / ε) + κ)` over the failures at a known time. -/
theorem near_time_held (hr : ∀ r ∈ rows, r.Fits x₁) {t ε z κ b : ℝ} (ht : t < x₁) (hε : 0 < ε) (hε' : ε < x₁ - t) (h1 : 0 < t - γ) (h2 : t - γ ≤ ε)
    (hb : 0 < b) (hκ : ∀ c, 0 < c → κ ≤ -log c - L.h (z + c)) :
    overFails rows (fun x => log (x - t) + log (log ((x - t) / ε)) + κ) ≤ loss L rows γ (b * log (t - γ) - z, b) := by
  refine floor_over_fails hr (by linarith) (show ((b * log (t - γ) - z, b) : ℝ × ℝ) ∈ half from hb) fun x hx => ?_
  have a1 : 0 < x - t := by linarith
  have a2 : 0 < x - γ := by linarith
  have a3 : 1 < (x - t) / ε := (one_lt_div hε).2 (by linarith)
  have a4 : (x - t) / ε ≤ (x - γ) / (t - γ) := div_le_div₀ a2.le (by linarith) h1 h2
  set G := log ((x - γ) / (t - γ))
  have g1 : log ((x - t) / ε) ≤ G := log_le_log (by linarith) a4
  have g0 : 0 < log ((x - t) / ε) := log_pos a3
  have gpos := g0.trans_le g1
  have hc := hκ (b * G) (mul_pos hb gpos)
  rw [log_mul hb.ne' gpos.ne'] at hc
  have e : std x γ (b * log (t - γ) - z, b) = z + b * G := by
    show b * log (x - γ) - (b * log (t - γ) - z) = _
    simp only [G]; rw [log_div a2.ne' h1.ne']; ring
  show _ ≤ log (x - γ) - log b - L.h (std x γ (b * log (t - γ) - z, b))
  rw [e]
  have := log_le_log a1 (show x - t ≤ x - γ by linarith)
  have := log_le_log g0 g1
  linarith

/-- **Lemma 2** of offset_bounds.rst, the number for `κ`: for any `c₀` with `σ = -(log f₀)'(z + c₀) > 0`, `1 + log σ - σ c₀ - log f₀(z + c₀)` will do. -/
theorem near_time_number {z c₀ : ℝ} (hσ : 0 < -L.h' (z + c₀)) {c : ℝ} (hc : 0 < c) :
    1 + log (-L.h' (z + c₀)) - -L.h' (z + c₀) * c₀ - L.h (z + c₀) ≤ -log c - L.h (z + c) := by
  have h1 := L.h_le (z + c₀) (z + c)
  have h2 := log_le_sub_one_of_pos (mul_pos hσ hc)
  rw [log_mul hσ.ne' hc.ne'] at h2
  linarith

/-- After **Lemma 2** of offset_bounds.rst: "it goes to infinity as `ε` goes to 0". -/
theorem near_time_grows (hr : ∀ r ∈ rows, r.Fits x₁) (h1 : ∃ r ∈ rows, r.seen = .failedAt x₁) {t : ℝ} (ht : t < x₁) (κ : ℝ) :
    Tendsto (fun ε => overFails rows fun x => log (x - t) + log (log ((x - t) / ε)) + κ) (𝓝[>] 0) atTop := by
  have each : ∀ x, x₁ ≤ x → Tendsto (fun ε => log (x - t) + log (log ((x - t) / ε)) + κ) (𝓝[>] 0) atTop := fun x hx => by
    refine tendsto_atTop_add_const_right _ _ (tendsto_atTop_add_const_left _ _ (tendsto_log_atTop.comp (tendsto_log_atTop.comp ?_)))
    have : Tendsto (fun ε : ℝ => (x - t) * ε⁻¹) (𝓝[>] 0) atTop := tendsto_inv_nhdsGT_zero.const_mul_atTop (by linarith)
    exact this.congr fun ε => (div_eq_mul_inv _ _).symm
  obtain ⟨r₁, hm, hs⟩ := h1
  obtain ⟨as, bs, rfl⟩ := List.append_of_mem hm
  have low : ∀ l : List OffRow, (∀ r ∈ l, r.Fits x₁) → ∀ᶠ ε in 𝓝[>] (0 : ℝ), 0 ≤ overFails l fun x => log (x - t) + log (log ((x - t) / ε)) + κ := by
    intro l
    induction l with
    | nil => intro _; simp [overFails]
    | cons r l ih =>
      intro hl
      obtain ⟨hn, hfit⟩ := hl r (by simp)
      have h2 : ∀ᶠ ε in 𝓝[>] (0 : ℝ), 0 ≤ (match r.seen with | .failedAt x => r.n * (log (x - t) + log (log ((x - t) / ε)) + κ) | _ => (0 : ℝ)) := by
        obtain ⟨seen, n⟩ := r
        cases seen with
        | failedAt x => filter_upwards [(each x hfit).eventually_ge_atTop 0] with ε hε using mul_nonneg (le_of_lt hn) hε
        | _ => simp
      filter_upwards [h2, ih fun r h => hl r (by simp [h])] with ε h3 h4
      simp only [overFails, List.map_cons, List.sum_cons] at h4 ⊢
      exact add_nonneg h3 h4
  have h3 := low as fun r h => hr r (by simp [h])
  have h4 := low bs fun r h => hr r (by simp [h])
  have hn := (hr r₁ (by simp)).1
  refine tendsto_atTop_mono' _ ?_ ((each x₁ le_rfl).const_mul_atTop hn)
  filter_upwards [h3, h4] with ε h5 h6
  simp only [overFails, List.map_append, List.sum_append, List.map_cons, List.sum_cons, hs] at h5 h6 ⊢
  linarith

#print axioms one_number_left
#print axioms quantile_held
#print axioms running_left_out
#print axioms far_shape_held
#print axioms far_location_held
#print axioms far_both_rise
#print axioms far_numbers
#print axioms near_time_held
#print axioms near_time_number
#print axioms near_time_grows

end Surpyval.OffsetBoundsRows
