import SurpyvalProofs.GammaBetaGompertzGompertz
import SurpyvalProofs.GammaBetaGompertzOneSidedRows
import SurpyvalProofs.GammaBetaGompertzInvGaussEdge

/-!
# The ways out of a Gompertz

`docs/proofs/gamma_beta_gompertz.rst`, for Theorem 3, any rows without truncation. If no one age explains every row, one row outlived an age `p` and another failed by an earlier age `q`. Together with these two, no other row can keep the log-likelihood up, unless the shape goes to minus infinity.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzGompertz

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzInvGauss

variable {b r t x y s θ : ℝ} {rows : List Row}

/-- What a row adds. -/
noncomputable def term (row : Row) (s r : ℝ) : ℝ := log (lawSeen (gompDens s r) (gompSurv s r) row)

/-- The log-likelihood in the shape and the log of the rate. -/
noncomputable def gLik (rows : List Row) (p : ℝ × ℝ) : ℝ := lawLogLik (gompDens p.1 (exp p.2)) (gompSurv p.1 (exp p.2)) rows

lemma surv_start (s r : ℝ) : gompSurv s r 0 = 1 := by simp only [gompSurv, haz_zero, neg_zero, exp_zero]

lemma gLik_sum (h : ∀ row ∈ rows, row.Plain) (p : ℝ × ℝ) : gLik rows p = (rows.map fun row => row.n * term row p.1 (exp p.2)).sum := lawLogLik_whole h (surv_start _ _)

lemma unit_eq (s x : ℝ) : s * unitHaz s x = exp (s * x) - 1 := by
  unfold unitHaz gompHaz; split_ifs with h
  · simp [h]
  · field_simp

/-- `x` at least, for a rising hazard, and `x e^{s x}` at least for a falling one. -/
lemma unit_low (hx : 0 < x) : (0 ≤ s → x ≤ unitHaz s x) ∧ (s ≤ 0 → x * exp (s * x) ≤ unitHaz s x) := by
  constructor <;> intro h
  · rcases eq_or_lt_of_le h with e | e
    · subst e; simp [unitHaz, gompHaz]
    · have := unit_eq s x
      have := add_one_le_exp (s * x)
      by_contra k; nlinarith [mul_lt_mul_of_pos_left (not_le.1 k) e]
  · rcases eq_or_lt_of_le h with e | e
    · subst e; simp [unitHaz, gompHaz]
    · have a := unit_eq s x
      have q := add_one_le_exp (-(s * x))
      have m := mul_le_mul_of_nonneg_right q (exp_pos (s * x)).le
      rw [← exp_add, neg_add_cancel, exp_zero] at m
      by_contra k; nlinarith [mul_lt_mul_of_neg_left (not_le.1 k) e]

/-- The hazard over what it has added up to is at most `max s 0 + 1 / x`. -/
lemma hazard_most (hx : 0 < x) : exp (s * x) / unitHaz s x ≤ max s 0 + x⁻¹ := by
  have u := unit_pos s hx
  rw [div_le_iff₀ u, add_mul]
  have e := unit_eq s x
  rcases le_total 0 s with h | h
  · have := (unit_low (s := s) hx).1 h
    have q : 1 ≤ x⁻¹ * unitHaz s x := by rw [inv_mul_eq_div, le_div_iff₀ hx]; linarith
    rw [max_eq_left h]; linarith
  · have := (unit_low (s := s) hx).2 h
    have q : exp (s * x) ≤ x⁻¹ * unitHaz s x := by rw [inv_mul_eq_div, le_div_iff₀ hx]; linarith
    rw [max_eq_right h]; linarith

/-- By a later age the hazard has added up to more: by the factor `e^{max s 0 (p - q)}` at least. -/
lemma unit_ratio {q p : ℝ} (hq : 0 < q) (hqp : q < p) : exp (max s 0 * (p - q)) * unitHaz s q ≤ unitHaz s p := by
  rcases le_or_gt s 0 with h | h
  · rw [max_eq_right h, zero_mul, exp_zero, one_mul]; exact (haz_mono one_pos hqp).le
  · rw [max_eq_left h.le]
    have e1 := unit_eq s q
    have e2 := unit_eq s p
    have e3 : exp (s * (p - q)) * exp (s * q) = exp (s * p) := by rw [← exp_add]; congr 1; ring
    have : 1 ≤ exp (s * (p - q)) := one_le_exp (mul_nonneg h.le (by linarith))
    refine le_of_mul_le_mul_left ?_ h
    calc s * (exp (s * (p - q)) * unitHaz s q) = exp (s * (p - q)) * (s * unitHaz s q) := by ring
      _ ≤ s * unitHaz s p := by rw [e1, e2, mul_sub, e3]; linarith

lemma haz_pos (hr : 0 < r) (hx : 0 < x) : 0 < gompHaz s r x := by have := haz_mono (b := s) hr hx; rwa [haz_zero] at this

/-- The term of an exact failure. -/
lemma exact_term (hr : 0 < r) (hx : 0 < x) : log (gompDens s r x) = log (gompHaz s r x) - gompHaz s r x + log (exp (s * x) / unitHaz s x) := by
  have u := unit_pos s hx
  unfold gompDens
  rw [log_mul (by positivity) (exp_pos _).ne', log_exp, haz_scale s r, log_mul hr.ne' (exp_pos _).ne', log_mul hr.ne' u.ne', log_div (exp_pos _).ne' u.ne']; ring

lemma range_term (hr : 0 < r) (hx : 0 ≤ x) (hxy : x < y) : 0 < gompSurv s r x - gompSurv s r y ∧ gompSurv s r x - gompSurv s r y ≤ exp (-gompHaz s r x) ∧ gompSurv s r x - gompSurv s r y ≤ gompHaz s r y ∧ gompSurv s r x - gompSurv s r y ≤ gompHaz s r y - gompHaz s r x := by
  have m := haz_mono (b := s) hr hxy
  have x0 : 0 ≤ gompHaz s r x := by have := (haz_mono (b := s) hr).monotone hx; rwa [haz_zero] at this
  have e1 : gompSurv s r x ≤ 1 := by unfold gompSurv; exact exp_le_one_iff.2 (by linarith)
  have e2 := exp_lt_exp.2 (neg_lt_neg m)
  have e3 := exp_pos (-gompHaz s r y)
  have key : gompSurv s r x - gompSurv s r y ≤ gompHaz s r y - gompHaz s r x := by
    have a := add_one_le_exp (-(gompHaz s r y - gompHaz s r x))
    have b : gompSurv s r y = gompSurv s r x * exp (-(gompHaz s r y - gompHaz s r x)) := by unfold gompSurv; rw [← exp_add]; congr 1; ring
    have c : 0 < gompSurv s r x := exp_pos _
    rw [b]; nlinarith
  unfold gompSurv at *
  exact ⟨by linarith, by linarith, by linarith, key⟩

lemma log_half {h : ℝ} (h0 : 0 < h) : log h ≤ h / 2 := by
  have a := log_le_sub_one_of_pos (by positivity : 0 < h / 2)
  rw [log_div h0.ne' two_ne_zero] at a
  linarith [log_two_lt_d9]

/-- What any row adds at most, and what one adds that is known to have outlived `p`, or to have failed by `q`. -/
lemma term_most {row : Row} (h : row.Plain) : ∃ C, 1 ≤ C ∧ ∀ s r, 0 < r → term row s r ≤ log (max s 0 + C) ∧ (0 < lowEnd row → term row s r ≤ log (max s 0 + C) - gompHaz s r (lowEnd row) / 2) ∧
    ∀ q : ℝ, highEnd row = q → term row s r ≤ log (max s 0 + C) + log (gompHaz s r q) := by
  -- a chance `P` between 0 and 1
  have range : ∀ (P s r : ℝ) (lo : ℝ) (up : WithTop ℝ), 0 < r → 0 ≤ lo → 0 < P → P ≤ exp (-gompHaz s r lo) → (∀ q : ℝ, up = q → P ≤ gompHaz s r q) →
      log P ≤ log (max s 0 + 1) ∧ (0 < lo → log P ≤ log (max s 0 + 1) - gompHaz s r lo / 2) ∧ ∀ q : ℝ, up = q → log P ≤ log (max s 0 + 1) + log (gompHaz s r q) := fun P s r lo up hr hlo hP h1 h2 => by
    have l0 : 0 ≤ log (max s 0 + 1) := log_nonneg (by linarith [le_max_right s 0])
    have x0 : 0 ≤ gompHaz s r lo := by have := (haz_mono (b := s) hr).monotone hlo; rwa [haz_zero] at this
    have a := log_le_log hP h1
    rw [log_exp] at a
    exact ⟨by linarith, fun _ => by linarith, fun q hq => by have := log_le_log hP (h2 q hq); linarith⟩
  obtain ⟨seen, l, w, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := h
  cases seen with
  | failedAt x =>
    have hx : 0 < x := hl.1
    refine ⟨1 + x⁻¹, by have := inv_pos.2 hx; linarith, fun s r hr => ?_⟩
    have e := exact_term (s := s) hr hx
    have H := haz_pos (s := s) hr hx
    have k : log (exp (s * x) / unitHaz s x) ≤ log (max s 0 + (1 + x⁻¹)) := log_le_log (div_pos (exp_pos _) (unit_pos s hx)) ((hazard_most hx).trans (by linarith))
    have a := log_le_sub_one_of_pos H
    have b := log_half H
    change log (gompDens s r x) ≤ _ ∧ (_ → log (gompDens s r x) ≤ _ - gompHaz s r x / 2) ∧ ∀ q : ℝ, (x : WithTop ℝ) = q → log (gompDens s r x) ≤ _
    rw [e]
    refine ⟨by linarith, fun _ => by linarith, fun q hq => ?_⟩
    have : x = q := WithTop.coe_inj.1 hq
    rw [← this]; linarith
  | running x => exact ⟨1, le_rfl, fun s r hr => range _ s r x ⊤ hr hl.1 (exp_pos _) le_rfl fun q hq => absurd hq (WithTop.top_ne_coe)⟩
  | failedBy x =>
    refine ⟨1, le_rfl, fun s r hr => ?_⟩
    obtain ⟨a1, a2, a3, -⟩ := range_term (s := s) hr le_rfl hl.1
    exact range _ s r 0 x hr le_rfl a1 a2 fun q hq => by rw [← WithTop.coe_inj.1 hq]; exact a3
  | failedBetween a b =>
    refine ⟨1, le_rfl, fun s r hr => ?_⟩
    obtain ⟨a1, a2, a3, -⟩ := range_term (s := s) hr hl.1 hl.2.1
    exact range _ s r a b hr hl.1 a1 a2 fun q hq => by rw [← WithTop.coe_inj.1 hq]; exact a3

/-- Two of the numbers of a list, none of them above 0, are at least the sum. -/
lemma sum_two {α : Type*} [DecidableEq α] {l : List α} {f : α → ℝ} (h : ∀ x ∈ l, f x ≤ 0) {a b : α} (ha : a ∈ l) (hb : b ∈ l) (hne : a ≠ b) : (l.map f).sum ≤ f a + f b := by
  have single : ∀ {m : List α}, (∀ x ∈ m, f x ≤ 0) → ∀ {c : α}, c ∈ m → (m.map f).sum ≤ f c := fun {m} hm c hc => by
    rw [((List.perm_cons_erase hc).map f).sum_eq, List.map_cons, List.sum_cons]
    have : ((m.erase c).map f).sum ≤ 0 := by
      have := List.sum_le_sum (l := m.erase c) (f := f) (g := fun _ => (0 : ℝ)) fun y hy => hm y (List.mem_of_mem_erase hy)
      simpa using this
    linarith
  rw [((List.perm_cons_erase ha).map f).sum_eq, List.map_cons, List.sum_cons]
  have := single (m := l.erase a) (fun x hx => h x (List.mem_of_mem_erase hx)) ((List.mem_erase_of_ne hne.symm).2 hb)
  linarith

/-- One bound for all rows. -/
lemma common_most (h : ∀ row ∈ rows, row.Plain) : ∃ C, 1 ≤ C ∧ ∀ row ∈ rows, ∀ s r, 0 < r → term row s r ≤ log (max s 0 + C) ∧ (0 < lowEnd row → term row s r ≤ log (max s 0 + C) - gompHaz s r (lowEnd row) / 2) ∧
    ∀ q : ℝ, highEnd row = q → term row s r ≤ log (max s 0 + C) + log (gompHaz s r q) := by
  induction rows with
  | nil => exact ⟨1, le_rfl, fun row hr => absurd hr List.not_mem_nil⟩
  | cons a l ih =>
    obtain ⟨C, hC, k⟩ := ih fun row hr => h row (by simp [hr])
    obtain ⟨C', hC', k'⟩ := term_most (h a (by simp))
    refine ⟨max C C', hC.trans (le_max_left _ _), fun row hr s r h0 => ?_⟩
    have m0 := le_max_right s 0
    rcases List.mem_cons.1 hr with e | e
    · subst e
      obtain ⟨a1, a2, a3⟩ := k' s r h0
      have : log (max s 0 + C') ≤ log (max s 0 + max C C') := log_le_log (by linarith) (by linarith [le_max_right C C'])
      exact ⟨by linarith, fun h => by linarith [a2 h], fun q hq => by linarith [a3 q hq]⟩
    · obtain ⟨a1, a2, a3⟩ := k row e s r h0
      have : log (max s 0 + C) ≤ log (max s 0 + max C C') := log_le_log (by linarith) (by linarith [le_max_left C C'])
      exact ⟨by linarith, fun h => by linarith [a2 h], fun q hq => by linarith [a3 q hq]⟩

/-- `N log(z + C) + β (u - z d) - α e^u` falls at least as fast as a line on every side. -/
lemma falls_away {N C α β d : ℝ} (hN : 0 < N) (hC : 1 ≤ C) (hα : 0 < α) (hβ : 0 < β) (hd : 0 < d) : ∃ B, ∀ z u : ℝ, 0 ≤ z → N * log (z + C) + β * (u - z * d) - α * exp u ≤ B - β * |u| - β * d / 2 * z := by
  set κ := 2 * β / α with hκ
  have κ0 : 0 < κ := by positivity
  set z₀ := 2 * N / (β * d) with hz₀
  have z0 : 0 < z₀ := by positivity
  refine ⟨N * (C / z₀ + log z₀ - 1) + 2 * β * |1 - log κ|, fun z u hz => ?_⟩
  have a : log (z + C) ≤ (z + C) / z₀ + log z₀ - 1 := by
    have := log_le_sub_one_of_pos (div_pos (by linarith : 0 < z + C) z0)
    rw [log_div (by linarith) z0.ne'] at this; linarith
  have a' := mul_le_mul_of_nonneg_left a hN.le
  have e1 : N * (z / z₀) = β * d / 2 * z := by rw [hz₀]; field_simp
  have e2 : N * ((z + C) / z₀ + log z₀ - 1) = N * (z / z₀) + N * (C / z₀ + log z₀ - 1) := by ring
  have c : β * u + β * |u| ≤ α * exp u + 2 * β * |1 - log κ| := by
    rcases le_total u 0 with h | h
    · rw [abs_of_nonpos h]
      have := exp_pos u
      have : 0 ≤ α * exp u + 2 * β * |1 - log κ| := by positivity
      linarith
    · rw [abs_of_nonneg h]
      have k := add_one_le_exp (u - log κ)
      rw [exp_sub, exp_log κ0, le_div_iff₀ κ0] at k
      have k' := mul_le_mul_of_nonneg_left k hα.le
      have e : α * ((u - log κ + 1) * κ) = 2 * β * (u - log κ + 1) := by rw [hκ]; field_simp
      rw [e] at k'
      have := mul_le_mul_of_nonneg_left (neg_abs_le (1 - log κ)) (by positivity : 0 ≤ 2 * β)
      linarith
  linarith

/-- **For Theorem 3** of gamma_beta_gompertz.rst. No age explains every row. In the shape `s` and what the hazard `H(q)` has added up to by some age `q` of the rows, the log-likelihood falls at least as fast as a line on every side, but for `s` going to minus infinity. -/
theorem gompertz_falls (h : ∀ row ∈ rows, row.Plain) (hno : ¬OneAgeExplains rows) : ∃ q d β B : ℝ, 0 < q ∧ 0 < d ∧ 0 < β ∧ ∀ s θ : ℝ, gLik rows (s, θ) ≤ B - β * |log (gompHaz s (exp θ) q) + max s 0 * d| - β * d / 2 * max s 0 := by
  classical
  obtain ⟨A, hA, D, hD, q, eq, q0, lt⟩ := GammaBetaGompertzInvGaussEdge.crossed h hno
  obtain ⟨C, hC, k⟩ := common_most h
  have nA := (h A hA).1.1
  have nD := (h D hD).1.1
  have hne : A ≠ D := by
    rintro rfl
    have := (h A hA)
    obtain ⟨seen, l, w, n⟩ := A
    obtain ⟨⟨-, -, hl⟩, -, -⟩ := this
    cases seen with
    | failedAt x => exact lt.ne (WithTop.coe_inj.1 eq).symm
    | running x => exact absurd eq WithTop.top_ne_coe
    | failedBy x => exact absurd (q0.trans lt) (lt_irrefl _)
    | failedBetween a b =>
      have e : b = q := WithTop.coe_inj.1 eq
      have a1 : a < b := hl.2.1
      have a2 : q < a := lt
      linarith
  set N := (rows.map fun row => row.n).sum with hN
  have N0 : 0 < N := List.sum_pos _ (fun x hx => by obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hx; exact (h row hr).1.1) (by
    intro e; rw [List.map_eq_nil_iff] at e; rw [e] at hA; exact absurd hA List.not_mem_nil)
  set d := lowEnd A - q with hd
  have d0 : 0 < d := sub_pos.2 lt
  obtain ⟨B, hB⟩ := falls_away N0 hC (by positivity : 0 < A.n / 2) nD d0
  refine ⟨q, d, D.n, B, q0, d0, nD, fun s θ => ?_⟩
  have r0 := exp_pos θ
  have m0 := le_max_right s 0
  have Hq := haz_pos (s := s) r0 q0
  have l0 : 0 ≤ log (max s 0 + C) := log_nonneg (by linarith)
  refine le_trans ?_ (hB (max s 0) (log (gompHaz s (exp θ) q) + max s 0 * d) m0)
  have ratio : exp (log (gompHaz s (exp θ) q) + max s 0 * d) ≤ gompHaz s (exp θ) (lowEnd A) := by
    rw [exp_add, exp_log Hq, haz_scale s, haz_scale s _ (lowEnd A)]
    have := mul_le_mul_of_nonneg_left (unit_ratio (s := s) q0 lt) r0.le
    linarith
  set f : Row → ℝ := fun row => (if row = A then -(A.n / 2 * gompHaz s (exp θ) (lowEnd A)) else 0) + (if row = D then D.n * min 0 (log (gompHaz s (exp θ) q)) else 0) with hf
  have Hp := haz_pos (s := s) r0 (q0.trans lt)
  have fA : f A = -(A.n / 2 * gompHaz s (exp θ) (lowEnd A)) := by simp [hf, hne]
  have fD : f D = D.n * min 0 (log (gompHaz s (exp θ) q)) := by simp [hf, hne.symm]
  have neg1 : f A ≤ 0 := by rw [fA]; have : 0 < A.n / 2 * gompHaz s (exp θ) (lowEnd A) := by positivity
                            linarith
  have neg2 : f D ≤ 0 := by rw [fD]; exact mul_nonpos_of_nonneg_of_nonpos nD.le (min_le_left _ _)
  have fo : ∀ row, row ≠ A → row ≠ D → f row = 0 := fun row h1 h2 => by simp [hf, h1, h2]
  have t : gLik rows (s, θ) ≤ (rows.map fun row => row.n * log (max s 0 + C) + f row).sum := by
    rw [gLik_sum h]
    refine List.sum_le_sum fun row hr => ?_
    obtain ⟨a1, a2, a3⟩ := k row hr s (exp θ) r0
    have n0 := (h row hr).1.1
    by_cases e1 : row = A
    · subst e1; rw [fA]; have := mul_le_mul_of_nonneg_left (a2 (q0.trans lt)) n0.le; simp only; linarith
    · by_cases e2 : row = D
      · subst e2; rw [fD]
        have := mul_le_mul_of_nonneg_left (le_min a1 (a3 q eq)) n0.le
        rw [show min (log (max s 0 + C)) (log (max s 0 + C) + log (gompHaz s (exp θ) q)) = log (max s 0 + C) + min 0 (log (gompHaz s (exp θ) q)) by rw [← min_add_add_left, add_zero]] at this
        simp only; linarith
      · rw [fo row e1 e2, add_zero]; exact mul_le_mul_of_nonneg_left a1 n0.le
  rw [List.sum_map_add, List.sum_map_mul_right] at t
  have two := sum_two (f := f) (fun row hr => by
    by_cases e1 : row = A
    · rw [e1]; exact neg1
    · by_cases e2 : row = D
      · rw [e2]; exact neg2
      · rw [fo row e1 e2]) hA hD hne
  rw [fA, fD] at two
  have u1 := mul_le_mul_of_nonneg_left (min_le_right 0 (log (gompHaz s (exp θ) q))) nD.le
  have u2 := mul_le_mul_of_nonneg_left ratio (by positivity : 0 ≤ A.n / 2)
  have u3 : D.n * (log (gompHaz s (exp θ) q) + max s 0 * d - max s 0 * d) = D.n * log (gompHaz s (exp θ) q) := by ring
  rw [u3]; linarith

lemma unit_log (hx : 0 < x) : |log (unitHaz s x)| ≤ |log x| + |s| * x := by
  have u := unit_pos s hx
  have lx := neg_abs_le (log x)
  have lx' := le_abs_self (log x)
  rcases le_total 0 s with h | h
  · have a := log_le_log hx ((unit_low (s := s) hx).1 h)
    have b : unitHaz s x ≤ x * exp (s * x) := by
      have := haz_slope s 1
      have e := unit_eq s x
      rcases eq_or_lt_of_le h with e0 | e0
      · subst e0; simp [unitHaz, gompHaz]
      · have q := add_one_le_exp (-(s * x))
        have m := mul_le_mul_of_nonneg_right q (exp_pos (s * x)).le
        rw [← exp_add, neg_add_cancel, exp_zero] at m
        by_contra k; nlinarith [mul_lt_mul_of_pos_left (not_le.1 k) e0]
    have c := log_le_log u b
    rw [log_mul hx.ne' (exp_pos _).ne', log_exp] at c
    have : 0 ≤ s * x := by positivity
    rw [abs_of_nonneg h, abs_le]; constructor <;> linarith
  · have a := log_le_log (mul_pos hx (exp_pos (s * x))) ((unit_low (s := s) hx).2 h)
    rw [log_mul hx.ne' (exp_pos _).ne', log_exp] at a
    have b : unitHaz s x ≤ x := by
      have e := unit_eq s x
      rcases eq_or_lt_of_le h with e0 | e0
      · subst e0; simp [unitHaz, gompHaz]
      · have q := add_one_le_exp (s * x)
        by_contra k; nlinarith [mul_lt_mul_of_neg_left (not_le.1 k) e0]
    have c := log_le_log u b
    have : 0 ≤ -s * x := mul_nonneg (by linarith) hx.le
    rw [abs_of_nonpos h, abs_le]; constructor <;> linarith

/-- So if, for shapes far below 0, the log-likelihood is below `e` as long as `H(q)` is bounded, it is below `e` outside a closed and bounded set. -/
theorem gompertz_ways (h : ∀ row ∈ rows, row.Plain) (hno : ¬OneAgeExplains rows) {e : ℝ} (far : ∀ q Z : ℝ, 0 < q → ∃ S : ℝ, ∀ s θ : ℝ, s ≤ -S → gompHaz s (exp θ) q ≤ Z → gLik rows (s, θ) < e) :
    ∃ K ⊆ (univ : Set (ℝ × ℝ)), IsCompact K ∧ ∀ p ∈ univ, p ∉ K → gLik rows p < e := by
  obtain ⟨q, d, β, B, q0, d0, β0, f⟩ := gompertz_falls h hno
  set G := |B - e| / β + 1 with hG
  have G0 : 0 < G := by positivity
  have hB : B - e < β * G := by
    rw [hG, mul_add, mul_div_cancel₀ _ β0.ne']; linarith [le_abs_self (B - e)]
  obtain ⟨S, hS⟩ := far q (exp G) q0
  set M := max |S| (2 * G / d) with hM
  have M0 : 0 ≤ M := (abs_nonneg S).trans (le_max_left _ _)
  set T := G + M * d + |log q| + M * q with hT
  refine ⟨Icc (-M) M ×ˢ Icc (-T) T, subset_univ _, isCompact_Icc.prod isCompact_Icc, ?_⟩
  rintro ⟨s, θ⟩ - hK
  by_contra hn
  have hn : e ≤ gLik rows (s, θ) := not_lt.1 hn
  have k := f s θ
  have m0 := le_max_right s 0
  set u := log (gompHaz s (exp θ) q) + max s 0 * d with hu
  have a0 := abs_nonneg u
  have z0 : 0 ≤ β * d / 2 * max s 0 := by positivity
  have u1 : |u| < G := by
    have : β * |u| < β * G := by linarith
    exact lt_of_mul_lt_mul_left this β0.le
  have s1 : max s 0 < 2 * G / d := by
    have : β * d / 2 * max s 0 < β * G := by have : 0 ≤ β * |u| := by positivity
                                             linarith
    rw [lt_div_iff₀ d0]
    have h2 : β * (max s 0 * d) < β * (2 * G) := by linarith
    exact lt_of_mul_lt_mul_left h2 β0.le
  have Hq := haz_pos (s := s) (exp_pos θ) q0
  have hZ : gompHaz s (exp θ) q ≤ exp G := by
    rw [← log_le_iff_le_exp Hq]
    have : 0 ≤ max s 0 * d := by positivity
    linarith [le_abs_self u]
  have s2 : -S < s := by
    by_contra k'
    exact absurd (hS s θ (not_lt.1 k') hZ) (not_lt.2 hn)
  have sM : |s| ≤ M := abs_le.2 ⟨by linarith [le_abs_self S, le_max_left |S| (2 * G / d)], (le_max_left s 0).trans (s1.le.trans (le_max_right _ _))⟩
  refine hK ⟨abs_le.1 sM, abs_le.1 ?_⟩
  have e1 : log (gompHaz s (exp θ) q) = θ + log (unitHaz s q) := by rw [haz_scale, log_mul (exp_pos _).ne' (unit_pos s q0).ne', log_exp]
  have w := abs_le.1 (unit_log (s := s) q0)
  have u2 := abs_lt.1 u1
  have w1 : |s| * q ≤ M * q := mul_le_mul_of_nonneg_right sM q0.le
  have w2 : 0 ≤ max s 0 * d := by positivity
  have w3 : max s 0 * d ≤ M * d := mul_le_mul_of_nonneg_right (s1.le.trans (le_max_right _ _)) d0.le
  have w4 : 0 ≤ M * d := by positivity
  rw [abs_le]
  constructor <;> linarith [w.1, w.2, u2.1, u2.2]

end Surpyval.GammaBetaGompertzGompertz

#print axioms Surpyval.GammaBetaGompertzGompertz.gompertz_falls
#print axioms Surpyval.GammaBetaGompertzGompertz.gompertz_ways
