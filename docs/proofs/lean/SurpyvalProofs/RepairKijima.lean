import SurpyvalProofs.RepairNone

/-!
# Imperfect repair: Kijima I and II, very old items (`docs/proofs/repair.rst`, Lemma 4)

As `q` grows without end with `c = (b - 1) log q` held, a Kijima model tends to one with a constant rate over each gap, `e ^ (η + c d)`,
with `d` the highest power of `q` in the row's age. `edge` is its log-likelihood, `F` of the page. `logLik_le_edge` is what the
page's Lemma 4 rests on here: for every shape and every `q ≥ 1` the likelihood is at most that of the edge and a number times
`|b - 1|`.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairKijima

open RepairAges RepairRows Rows RepairBest RepairAra RepairNone

variable {ι : Type*} [Fintype ι] {p : ℕ} {S : Rows ι p}

/-- `F` of the page: the log-likelihood of a constant rate over each gap. -/
noncomputable def edge (S : Rows ι p) (θ : ℝ × (Fin p → ℝ)) (c : ℝ) : ℝ :=
  (∑ r, if S.fail r then eta S θ r + c * S.d r else 0) - ∑ r, S.x r * exp (eta S θ r + c * S.d r)

/-! ## The edge is an Exponential life with one covariate more -/

/-- The rows of the edge: each on its own, from new, with the power of `q` as a covariate. -/
def edgeRows (S : Rows ι p) : Rows ι (p + 1) where
  x := S.x
  fail := S.fail
  z r := Matrix.vecCons (S.d r : ℝ) (S.z r)
  v _ _ := 0
  d _ := 0
  a _ := 0
  first r := r

/-- Its parameters. -/
def edgePar (θ : ℝ × (Fin p → ℝ)) (c : ℝ) : ℝ × (Fin (p + 1) → ℝ) := (θ.1, Matrix.vecCons c θ.2)

omit [Fintype ι] in
lemma eta_edge (θ : ℝ × (Fin p → ℝ)) (c : ℝ) (r : ι) : eta (edgeRows S) (edgePar θ c) r = eta S θ r + c * S.d r := by
  simp [eta, edgeRows, edgePar, Matrix.cons_dotProduct_cons]; ring

lemma edge_eq (θ : ℝ × (Fin p → ℝ)) (c q : ℝ) : (edgeRows S).logLik q 1 (edgePar θ c) = edge S θ c := by
  rw [logLik_exponential]
  simp only [eta_edge, edge]
  congr 1
  exact sum_congr rfl fun r _ => mul_comm _ _

lemma edgePar_surj (θ' : ℝ × (Fin (p + 1) → ℝ)) : ∃ θ c, θ' = edgePar θ c :=
  ⟨(θ'.1, Matrix.vecTail θ'.2), Matrix.vecHead θ'.2, by simp [edgePar]⟩

omit [Fintype ι] in
/-- Some item failed twice: a failure is not of its item's first row. -/
def Twice (S : Rows ι p) : Prop := ∃ r, S.fail r = true ∧ 0 < S.d r

omit [Fintype ι] in
lemma edge_legal (h : S.Legal) (ht : ¬S.Tied) (h2 : Twice S) : (edgeRows S).Legal where
  x_nonneg := h.x_nonneg
  running := h.running
  first_pos := h.x_pos ht
  first_new _ := rfl
  start _ _ := ⟨rfl, fun _ => rfl⟩
  later _ hr := absurd hr (lt_irrefl 0)
  same _ := rfl
  fails _ hr := hr
  some_fail := h.some_fail
  rank θ' h0 := by
    obtain ⟨θ, c, rfl⟩ := edgePar_surj θ'
    simp only [eta_edge] at h0
    have e1 : ∀ r, eta S θ r = 0 := fun r => by
      have := h0 (S.first r)
      rwa [h.first_new, h.eta_first, Nat.cast_zero, mul_zero, add_zero] at this
    obtain ⟨r, -, hr⟩ := h2
    have e2 := h0 r
    rw [e1, zero_add] at e2
    have e3 : c = 0 := (mul_eq_zero.1 e2).resolve_right (by exact_mod_cast hr.ne')
    rw [h.rank θ e1, e3]
    ext i
    · rfl
    · refine Fin.cases ?_ (fun j => ?_) i <;> simp [edgePar]

omit [Fintype ι] in
lemma edge_not_separates (h : S.Legal) (h2 : Twice S) (hs : ¬S.Separates) : ¬(edgeRows S).Separates := by
  rintro ⟨θ', h0, hle, r₁, hr₁⟩
  obtain ⟨θ, c, rfl⟩ := edgePar_surj θ'
  simp only [eta_edge] at h0 hle hr₁
  have hfirst : ∀ r, S.fail r = true → eta S θ r = 0 := fun r hr => by
    have := h0 (S.first r) (h.fails r hr)
    rwa [h.first_new, h.eta_first, Nat.cast_zero, mul_zero, add_zero] at this
  obtain ⟨r, hr, hd⟩ := h2
  have e2 := h0 r hr
  rw [hfirst r hr, zero_add] at e2
  have e3 : c = 0 := (mul_eq_zero.1 e2).resolve_right (by exact_mod_cast hd.ne')
  subst e3
  simp only [zero_mul, add_zero] at hle hr₁
  exact hs ⟨θ, hfirst, hle, r₁, hr₁⟩

/-- **Lemma 4** of repair.rst: `F` has a highest point. -/
theorem edge_has_best (h : S.Legal) (ht : ¬S.Tied) (h2 : Twice S) (hs : ¬S.Separates) :
    ∃ θ c, ∀ θ' c', edge S θ' c' ≤ edge S θ c := by
  obtain ⟨⟨q, b, θ'⟩, ⟨-, hb, -⟩, hbest⟩ := (best_iff_exponential (edge_legal h ht h2) (K := {0}) ⟨0, rfl⟩
    (by simp)).2 (edge_not_separates h h2 hs)
  obtain rfl : b = 1 := hb
  obtain ⟨θ, c, rfl⟩ := edgePar_surj θ'
  refine ⟨θ, c, fun θ' c' => ?_⟩
  have := hbest (0, 1, edgePar θ' c') ⟨rfl, rfl, Or.inl rfl⟩
  simpa only [edge_eq] using this

/-- **Lemma 4** of repair.rst: the points where `F` is above any number are a bounded set. -/
theorem edge_bounded (h : S.Legal) (ht : ¬S.Tied) (h2 : Twice S) (hs : ¬S.Separates) (M : ℝ) :
    ∃ R, ∀ θ c, M ≤ edge S θ c → ‖θ‖ ≤ R ∧ |c| ≤ R := by
  have hE := edge_legal h ht h2
  obtain ⟨r₀, -⟩ := h.some_fail
  have : Nonempty ι := ⟨r₀⟩
  obtain ⟨r₁, hr₁⟩ := Finite.exists_min S.x
  obtain ⟨R, hR⟩ := middle_shape hE (edge_not_separates h h2 hs) (Q := {(0, 1)}) (by rintro P rfl; exact ⟨le_rfl, one_pos⟩)
    (h.x_pos ht r₁) (by rintro P rfl r -; simpa [Rows.J, Rows.u, edgeRows] using hr₁ r)
    (C₀ := 0) (by rintro P rfl r -; simp) M
  refine ⟨R, fun θ c hM => ?_⟩
  have h3 := hR (0, 1) rfl (edgePar θ c) (by rw [edge_eq]; exact hM)
  have h4 : ‖θ.1‖ ≤ R := (norm_fst_le (edgePar θ c)).trans h3
  have h5 : ‖(Matrix.vecCons c θ.2 : Fin (p + 1) → ℝ)‖ ≤ R := (norm_snd_le (edgePar θ c)).trans h3
  have h0 : 0 ≤ R := (norm_nonneg _).trans h4
  refine ⟨norm_prod_le_iff.2 ⟨h4, (pi_norm_le_iff_of_nonneg h0).2 fun i => ?_⟩, ?_⟩
  · simpa using (norm_le_pi_norm _ i.succ).trans h5
  · simpa using (norm_le_pi_norm (Matrix.vecCons c θ.2 : Fin (p + 1) → ℝ) 0).trans h5

/-! ## One row, for `q ≥ 1` -/

lemma _root_.Surpyval.RepairAges.AgeAt.le_lead {v : ℝ → ℝ} {d : ℕ} {a : ℝ} (h : AgeAt v d a) {q : ℝ} (hq : 1 ≤ q) :
    v q ≤ v 1 * q ^ d := by
  obtain ⟨⟨c, c0, -, e⟩, -⟩ := h
  rw [e, e, sum_mul]
  refine sum_le_sum fun j hj => ?_
  rw [one_pow, mul_one]
  exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hq (mem_Icc.1 hj).2) (c0 j)

/-- A number that the logs of the ages, over the power of `q` that is theirs, do not pass: at the ends of all rows, and at the
starts of all but the first. -/
lemma exists_scaled_bound (h : S.Legal) (ht : ¬S.Tied) : ∃ Λ ≥ 0, ∀ q, 1 ≤ q → ∀ r, |log (S.u r q) - S.d r * log q| ≤ Λ ∧
    (0 < S.d r → |log (S.v r q) - S.d r * log q| ≤ Λ) := by
  set B : ι → ℝ := fun r => |log (S.x r)| + |log (S.a r)| + |log (S.u r 1)|
  refine ⟨∑ r, B r, sum_nonneg fun r _ => by positivity, fun q hq r => ?_⟩
  have hq0 : 0 < q := by linarith
  have hB : B r ≤ ∑ r, B r := single_le_sum (fun r _ => by positivity) (mem_univ r)
  rcases Nat.eq_zero_or_pos (S.d r) with hd | hd
  · refine ⟨?_, fun h => absurd h (by omega)⟩
    rw [hd, Rows.u, (h.start r hd).2]
    simp only [zero_add, Nat.cast_zero, zero_mul, sub_zero]
    exact le_trans (by simp only [B]; linarith [abs_nonneg (log (S.a r)), abs_nonneg (log (S.u r 1))]) hB
  · have hv := (h.later r hd).1
    have hp : 0 < q ^ S.d r := by positivity
    have h1 : S.a r * q ^ S.d r ≤ S.v r q := hv.lead_le hd hq0.le
    have h2 : S.u r q ≤ S.u r 1 * q ^ S.d r := by
      have := hv.le_lead hq
      have h3 : S.x r * 1 ≤ S.x r * q ^ S.d r := mul_le_mul_of_nonneg_left (one_le_pow₀ hq) (h.x_nonneg r)
      rw [Rows.u, Rows.u, add_mul]; linarith
    have h4 : 0 < S.a r * q ^ S.d r := mul_pos hv.lead hp
    have h5 := h.v_le_u r q
    have key : ∀ t, S.a r * q ^ S.d r ≤ t → t ≤ S.u r 1 * q ^ S.d r → |log t - S.d r * log q| ≤ ∑ r, B r := fun t h6 h7 => by
      have h8 := log_le_log h4 h6
      have h9 := log_le_log (h4.trans_le h6) h7
      have hu1 : 0 < S.u r 1 := h.u_pos (h.x_pos ht r) zero_le_one
      rw [log_mul hv.lead.ne' hp.ne', log_pow] at h8
      rw [log_mul hu1.ne' hp.ne', log_pow] at h9
      refine le_trans (abs_le.2 ⟨?_, ?_⟩) hB
      · simp only [B]; linarith [neg_abs_le (log (S.a r)), abs_nonneg (log (S.x r)), abs_nonneg (log (S.u r 1))]
      · simp only [B]; linarith [le_abs_self (log (S.u r 1)), abs_nonneg (log (S.x r)), abs_nonneg (log (S.a r))]
    exact ⟨key _ (h1.trans h5) h2, fun _ => key _ h1 (h5.trans h2)⟩

/-- The integral of a power over a stretch is its length times the power at one of its ages. -/
lemma exists_J_eq (h : S.Legal) {r : ι} (hx : 0 < S.x r) {q b : ℝ} (hv : 0 < S.v r q) (hb : 0 < b) :
    ∃ t, S.v r q < t ∧ t < S.u r q ∧ S.J r q b = S.x r * exp ((b - 1) * log t) := by
  have hlt : S.v r q < S.u r q := lt_add_of_pos_right _ hx
  obtain ⟨t, ⟨h1, h2⟩, h3⟩ := exists_hasDerivAt_eq_slope (fun t => t ^ b) (fun t => b * t ^ (b - 1)) hlt
    (fun t ht => (continuousAt_rpow_const _ _ (Or.inl (hv.trans_le ht.1).ne')).continuousWithinAt)
    fun t ht => hasDerivAt_rpow_const (Or.inl (hv.trans ht.1).ne')
  refine ⟨t, h1, h2, ?_⟩
  have e : S.u r q - S.v r q = S.x r := by rw [Rows.u]; ring
  rw [e, eq_div_iff hx.ne'] at h3
  rw [Rows.J, ← h3, mul_comm (b - 1), ← rpow_def_of_pos (hv.trans h1)]
  field_simp

/-- What `J` is next to `x e ^ (c d)`, `c = (b - 1) log q`, from below and, for `b ≥ 1/2`, from above. -/
lemma J_next (h : S.Legal) (ht : ¬S.Tied) {Λ : ℝ} (hΛ0 : 0 ≤ Λ) {q b : ℝ} (hq : 1 ≤ q) (hb : 0 < b) {r : ι}
    (hΛ : |log (S.u r q) - S.d r * log q| ≤ Λ ∧ (0 < S.d r → |log (S.v r q) - S.d r * log q| ≤ Λ)) :
    S.x r * exp ((b - 1) * log q * S.d r - |b - 1| * (Λ + 2)) ≤ S.J r q b ∧
      (1 / 2 ≤ b → S.J r q b ≤ S.x r * exp ((b - 1) * log q * S.d r + |b - 1| * (Λ + 2))) := by
  have hx := h.x_pos ht r
  have hq0 : 0 < q := by linarith
  have near : ∀ y, |y| ≤ Λ → |(b - 1) * y| ≤ |b - 1| * Λ := fun y hy => by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hy (abs_nonneg _)
  rcases Nat.eq_zero_or_pos (S.d r) with hd | hd
  · have hu : S.u r q = S.x r := by rw [Rows.u, (h.start r hd).2, zero_add]
    have hJ : S.J r q b = S.x r * exp ((b - 1) * log (S.x r)) * b⁻¹ := by
      rw [Rows.J, hu, (h.start r hd).2, zero_rpow hb.ne', sub_zero, div_eq_mul_inv, sub_mul, one_mul, exp_sub, exp_log hx,
        rpow_def_of_pos hx, mul_comm b]
      field_simp
    have h1 := hΛ.1
    rw [hu, hd, Nat.cast_zero, zero_mul, sub_zero] at h1
    have h2 := abs_le.1 (near _ h1)
    have hb1 : exp (-|b - 1|) ≤ b⁻¹ := by
      rw [exp_neg]
      refine inv_anti₀ hb ?_
      have := add_one_le_exp (b - 1)
      calc b ≤ exp (b - 1) := by linarith
        _ ≤ _ := exp_le_exp.2 (le_abs_self _)
    rw [hJ, hd, Nat.cast_zero, mul_zero, zero_sub, zero_add]
    refine ⟨?_, fun hb2 => ?_⟩
    · rw [mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ hx.le
      calc exp (-(|b - 1| * (Λ + 2))) ≤ exp (-(|b - 1| * Λ)) * exp (-|b - 1|) := by
            rw [← exp_add, exp_le_exp]; nlinarith [abs_nonneg (b - 1)]
        _ ≤ _ := mul_le_mul (exp_le_exp.2 h2.1) hb1 (exp_pos _).le (exp_pos _).le
    · rw [mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ hx.le
      have hb3 : b⁻¹ ≤ exp (2 * |b - 1|) := by
        have h3 : b⁻¹ ≤ 1 + 2 * |b - 1| := by
          rw [inv_le_iff_one_le_mul₀ hb]
          rcases le_total b 1 with h4 | h4
          · rw [abs_of_nonpos (by linarith)]; nlinarith
          · rw [abs_of_nonneg (by linarith)]; nlinarith
        linarith [add_one_le_exp (2 * |b - 1|)]
      calc _ ≤ exp (|b - 1| * Λ) * exp (2 * |b - 1|) := mul_le_mul (exp_le_exp.2 h2.2) hb3 (inv_nonneg.2 hb.le) (exp_pos _).le
        _ = _ := by rw [← exp_add]; congr 1; ring
  · have hv : 0 < S.v r q := (h.later r hd).1.pos hd hq0
    obtain ⟨t, h1, h2, h3⟩ := exists_J_eq h hx hv hb
    have ht1 : |log t - S.d r * log q| ≤ Λ := by
      have h4 := log_le_log hv h1.le
      have h5 := log_le_log (hv.trans h1) h2.le
      have h6 := abs_le.1 hΛ.1
      have h7 := abs_le.1 (hΛ.2 hd)
      exact abs_le.2 ⟨by linarith, by linarith⟩
    have h4 := abs_le.1 (near _ ht1)
    have h5 := abs_nonneg (b - 1)
    rw [h3]
    exact ⟨mul_le_mul_of_nonneg_left (exp_le_exp.2 (by linarith)) hx.le,
      fun _ => mul_le_mul_of_nonneg_left (exp_le_exp.2 (by linarith)) hx.le⟩

/-! ## The likelihood beside the edge -/

omit [Fintype ι] in
lemma eta_shift (θ : ℝ × (Fin p → ℝ)) (s : ℝ) (r : ι) : eta S (θ + (s, 0)) r = eta S θ r + s := by rw [eta_add, eta_const]

/-- **Lemma 4** of repair.rst, in one line: for every shape and every `q ≥ 1` the likelihood is at most that of the edge at `c = (b - 1) log q`
(and another constant) and a number times `|b - 1|`. -/
theorem logLik_le_edge (h : S.Legal) (ht : ¬S.Tied) : ∃ C ≥ 0, ∀ q, 1 ≤ q → ∀ b, 0 < b → ∀ θ, ∃ θ',
    S.logLik q b θ ≤ edge S θ' ((b - 1) * log q) + C * |b - 1| := by
  obtain ⟨Λ, hΛ0, hΛ⟩ := exists_scaled_bound h ht
  refine ⟨fails S * (2 * Λ + 2), by positivity, fun q hq b hb θ => ⟨θ + (-(|b - 1| * (Λ + 2)), 0), ?_⟩⟩
  have h1 : (∑ r, if S.fail r then eta S θ r + (b - 1) * log (S.u r q) else 0) ≤
      (∑ r, if S.fail r then eta S (θ + (-(|b - 1| * (Λ + 2)), 0)) r + (b - 1) * log q * S.d r else 0) +
        fails S * (2 * Λ + 2) * |b - 1| := by
    rw [mul_assoc, ← sum_fail_const, ← sum_add_distrib]
    refine sum_le_sum fun r _ => ?_
    split_ifs
    · rw [eta_shift]
      have h2 := (hΛ q hq r).1
      have h3 : (b - 1) * (log (S.u r q) - S.d r * log q) ≤ |b - 1| * Λ :=
        (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left h2 (abs_nonneg _))
      linarith
    · simp
  have h2 : ∑ r, S.x r * exp (eta S (θ + (-(|b - 1| * (Λ + 2)), 0)) r + (b - 1) * log q * S.d r) ≤
      ∑ r, exp (eta S θ r) * S.J r q b := sum_le_sum fun r _ => by
    have h3 := mul_le_mul_of_nonneg_left (J_next h ht hΛ0 hq hb (hΛ q hq r)).1 (exp_pos (eta S θ r)).le
    refine le_trans (le_of_eq ?_) h3
    rw [eta_shift, mul_left_comm, ← exp_add]
    congr 2; ring
  rw [Rows.logLik, edge]
  linarith

/-- **Lemma 4** of repair.rst, the approach: the likelihood comes as close to any value of the edge as asked for, as `q` grows. -/
theorem logLik_tendsto_edge (h : S.Legal) (ht : ¬S.Tied) (θ : ℝ × (Fin p → ℝ)) (c : ℝ) :
    Tendsto (fun q => S.logLik q (1 + c / log q) θ) atTop (𝓝 (edge S θ c)) := by
  obtain ⟨Λ, hΛ0, hΛ⟩ := exists_scaled_bound h ht
  have hε : Tendsto (fun q => |c / log q|) atTop (𝓝 0) := by
    simpa using (tendsto_const_nhds.div_atTop tendsto_log_atTop).abs
  have big : ∀ᶠ q : ℝ in atTop, 1 < q ∧ |c / log q| < 1 / 2 :=
    (eventually_gt_atTop 1).and (hε.eventually_lt_const (by norm_num))
  have hc : ∀ q, 1 < q → (1 + c / log q - 1) * log q = c := fun q hq => by
    have := log_pos hq
    rw [add_sub_cancel_left]; field_simp
  unfold Rows.logLik edge
  refine Tendsto.sub (tendsto_finsetSum _ fun r _ => ?_) (tendsto_finsetSum _ fun r _ => ?_)
  · split_ifs
    · refine tendsto_const_nhds.add ?_
      rw [← sub_zero (c * (S.d r : ℝ)), tendsto_iff_norm_sub_tendsto_zero]
      refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) (g := fun q => |c / log q| * Λ) ?_ (by simpa using hε.mul_const Λ)
      filter_upwards [big] with q hq
      have h2 := (hΛ q hq.1.le r).1
      have e : (1 + c / log q - 1) * log (S.u r q) - (c * S.d r - 0) = c / log q * (log (S.u r q) - S.d r * log q) := by
        have := log_pos hq.1
        field_simp; ring
      rw [e, norm_mul, Real.norm_eq_abs, Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_left h2 (abs_nonneg _)
    · exact tendsto_const_nhds
  · have h3 : Tendsto (fun q => S.J r q (1 + c / log q)) atTop (𝓝 (S.x r * exp (c * S.d r))) := by
      have lim : ∀ s : ℝ, Tendsto (fun q => S.x r * exp (c * S.d r + s * (|c / log q| * (Λ + 2)))) atTop (𝓝 (S.x r * exp (c * S.d r))) := fun s => by
        have : Tendsto (fun q => c * S.d r + s * (|c / log q| * (Λ + 2))) atTop (𝓝 (c * S.d r)) := by
          simpa using ((hε.mul_const (Λ + 2)).const_mul s).const_add (c * (S.d r : ℝ))
        exact ((continuous_exp.tendsto _).comp this).const_mul _
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (lim (-1)) (lim 1) ?_ ?_ <;> filter_upwards [big] with q hq
      · have h4 := abs_lt.1 hq.2
        have := (J_next h ht hΛ0 hq.1.le (show 0 < 1 + c / log q by linarith) (hΛ q hq.1.le r)).1
        rw [hc q hq.1, add_sub_cancel_left] at this
        refine le_trans (le_of_eq ?_) this
        congr 2; ring
      · have h4 := abs_lt.1 hq.2
        have := (J_next h ht hΛ0 hq.1.le (show 0 < 1 + c / log q by linarith) (hΛ q hq.1.le r)).2 (by linarith)
        rw [hc q hq.1, add_sub_cancel_left] at this
        refine le_trans this (le_of_eq ?_)
        congr 2; ring
    have e : exp (eta S θ r) * (S.x r * exp (c * S.d r)) = S.x r * exp (eta S θ r + c * S.d r) := by rw [exp_add]; ring
    rw [← e]
    exact h3.const_mul _

end Surpyval.RepairKijima
