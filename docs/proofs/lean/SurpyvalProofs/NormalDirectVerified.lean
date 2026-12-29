import SurpyvalProofs.NormalDirectRows
import SurpyvalProofs.NormalDirectRate
import SurpyvalProofs.NormalDirectLook

/-!
# The Normal and the LogNormal without a search: the steps, and what lets the fit say "verified"

Theorems 2 and 3 and Corollary 1 of `docs/proofs/normal_direct.rst`, of the likelihood of the rows, for the Normal and for the LogNormal.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.NormalDirectVerified

open NormalDirectLaw NormalDirectRange NormalDirectSteps NormalDirectRows
open LS (SeenRow seenChance odds oddsVec oddsVec_dot toLine toLine_pos toLine_surj RowsDetermine onLog onLog_legal logAges seenOnLog)

variable {p : ℕ} {ι : Type*} [Fintype ι] {D : ι → SeenRow p} {θ : Fin (p + 2) → ℝ}

/-! ## Theorem 2 -/

/-- With a failure at a known age, or between two, `F` is high near `b = 0`. -/
lemma fallOf_wall (hD : ∀ i, (D i).Legal) (hE : ∃ i, (D i).Ended) : (fallOf D).Wall := by
  intro _ R c
  classical
  obtain ⟨i, hi⟩ := hE
  -- a row adds at least this much for one unit
  let l := log (1 + |R|)
  have l0 : 0 ≤ l := log_nonneg (by linarith [abs_nonneg R])
  have ge : ∀ j, ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → ‖θ‖ ≤ R → -l ≤ rowVal (D j) θ := fun j θ hb hR => by
    have hr := (hD j).2
    simp only [rowVal]
    cases hs : (D j).seen <;> simp only [hs] at hr ⊢
    · rename_i x
      have b1 : θ 0 ≤ 1 + |R| := by
        have := (le_abs_self _).trans ((norm_le_pi_norm θ 0).trans (hR.trans (le_abs_self R)))
        linarith
      have := log_le_log hb b1
      have : 0 ≤ odds θ x (D j).z ^ 2 / 2 := by positivity
      linarith
    · rename_i x; linarith [psi_nonneg (-odds θ x (D j).z)]
    · rename_i x; linarith [psi_nonneg (odds θ x (D j).z)]
    · linarith [gapVal_nonneg (odds_lt hb hr (D j).z)]
  -- and the row `i` more and more
  obtain ⟨C, hC, near⟩ : ∃ C > 0, ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → -log (C * θ 0) ≤ rowVal (D i) θ := by
    have hr := (hD i).2
    simp only [SeenRow.Ended] at hi
    simp only [rowVal]
    cases hs : (D i).seen <;> simp only [hs] at hr hi ⊢
    · rename_i x
      refine ⟨1, one_pos, fun θ _ => ?_⟩
      have : 0 ≤ odds θ x (D i).z ^ 2 / 2 := by positivity
      rw [one_mul]; linarith
    · rename_i x y
      have hA := allArea_pos
      have := sub_pos.2 hr
      refine ⟨(y - x) / allArea, by positivity, fun θ hb => ?_⟩
      have := gapVal_near (odds_lt hb hr (D i).z)
      rw [odds_sub] at this
      rwa [show (y - x) / allArea * θ 0 = θ 0 * (y - x) / allArea by ring]
  let W := ∑ j ∈ Finset.univ.erase i, (D j).n
  have ni := (hD i).1
  let T := (c + W * l) / (D i).n
  refine ⟨exp (-T) / C, by positivity, fun θ hθ hR hG => ?_⟩
  have hb := (dom_iff D θ).1 hθ
  have e : (fallOf D).v ⬝ᵥ θ = θ 0 := by simp [fallOf]
  rw [e]
  have h1 : -(W * l) ≤ ∑ j ∈ Finset.univ.erase i, (D j).n * rowVal (D j) θ := by
    calc -(W * l) = ∑ j ∈ Finset.univ.erase i, (D j).n * -l := by rw [← Finset.sum_mul]; ring
      _ ≤ _ := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (ge j θ hb hR) (hD j).1.le
  have h2 := Finset.add_sum_erase Finset.univ (fun j => (D j).n * rowVal (D j) θ) (Finset.mem_univ i)
  have h3 : rowVal (D i) θ ≤ T := by
    rw [le_div_iff₀ ni]
    simp only [fallOf] at hG
    linarith
  have h4 := (near θ hb).trans h3
  rw [div_le_iff₀ hC, mul_comm, ← le_log_iff_exp_le (mul_pos hC hb)]
  linarith

/-- One step of the fit, in the numbers of the line. -/
noncomputable def normNewton (D : ι → SeenRow p) : (Fin (p + 2) → ℝ) → Fin (p + 2) → ℝ := (fallOf D).newton

/-- **Theorem 2** of normal_direct.rst. If the rows determine the unknowns, some unit failed at a known age or between two, and there is a best Normal, the steps go to it from any start with `b > 0`. From some step on the whole step is taken, and each distance is at most a constant
times the square of the one before. -/
theorem normal_newton (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) (hE : ∃ i, (D i).Ended) {s : ℝ} {k : ℝ × (Fin p → ℝ)} (hbest : IsNormBest D s k) {θ0 : Fin (p + 2) → ℝ} (h0 : 0 < θ0 0) :
    (∀ i, 0 < (normNewton D)^[i] θ0 0) ∧ Tendsto (fun i => (normNewton D)^[i] θ0) atTop (𝓝 (toLine s k)) ∧
      ∃ C N, ∀ i ≥ N, (fallOf D).stepLen ((normNewton D)^[i] θ0) = 1 ∧ ‖(normNewton D)^[i + 1] θ0 - toLine s k‖ ≤ C * ‖(normNewton D)^[i] θ0 - toLine s k‖ ^ 2 := by
  have hS := fallOf_smooth hD hd
  have low := (normal_best_iff_lowest hbest.1 k).1 hbest
  have next : ∀ i, (normNewton D)^[i + 1] θ0 = (fallOf D).newton ((normNewton D)^[i] θ0) := fun i => Function.iterate_succ_apply' _ _ _
  obtain ⟨a, b⟩ := hS.fall_newton_seq (fallOf_wall hD hE) low (x := fun i => (normNewton D)^[i] θ0) ((dom_iff D _).2 h0) next
  exact ⟨fun i => (dom_iff D _).1 (a i), b, hS.newton_ends low (x := fun i => (normNewton D)^[i] θ0) next b⟩

/-! ## Theorem 3 -/

/-- `σ_b = √((H⁻¹)_bb) / b`. -/
noncomputable def sigmaB (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ := √(((fallOf D).H θ)⁻¹ 0 0) / θ 0

/-- `κ(r) = √(r'H⁻¹r)` for the row `r` of the age `x`. -/
noncomputable def kappa (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) (x : ℝ) (z : Fin p → ℝ) : ℝ := (fallOf D).reach θ (oddsVec x z)

/-- What the look works out: `Λ` is at least `2 σ_b`; at least `κ(r) max(1, m(v) + 1/2)` for a unit still running, `v = -η`, and for one failed by an age, `v = η`; and at least 12 times each of the six products of Lemma 3 for one that failed between two. The largest of these, the page's `Λ`, is
such a number. -/
structure Covers (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) (Λ : ℝ) : Prop where
  pos : 0 < Λ
  spread : 2 * sigmaB D θ ≤ Λ
  rows : ∀ i, match (D i).seen with
    | .failedAt _ => True
    | .running x => kappa D θ x (D i).z * max 1 (left (-odds θ x (D i).z) + 1 / 2) ≤ Λ
    | .failedBy x => kappa D θ x (D i).z * max 1 (left (odds θ x (D i).z) + 1 / 2) ≤ Λ
    | .failedBetween x y => Six (odds θ x (D i).z) (odds θ y (D i).z) (kappa D θ x (D i).z) (kappa D θ y (D i).z) (θ 0 * (y - x) * sigmaB D θ) (Λ / 12)

lemma reach_b (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : (fallOf D).reach θ (Pi.single 0 1) = √(((fallOf D).H θ)⁻¹ 0 0) := by
  rw [Fall.reach]; congr 1
  simp only [single_dotProduct, one_mul, mulVec_single_one, col_apply]

lemma sigmaB_nonneg (hb : 0 < θ 0) : 0 ≤ sigmaB D θ := div_nonneg (sqrt_nonneg _) hb.le

/-- The look of the rows is one of `NormalDirectLook.lean`: along every line the second slope falls no faster than `e^(-Λ t)`. -/
lemma slow_of_covers (hD : ∀ i, (D i).Legal) (hb : 0 < θ 0) (hH : ((fallOf D).H θ).PosDef) {Λ T : ℝ} (hΛ : Covers D θ Λ) (hT : Λ * T ≤ log 2) : (fallOf D).Slow θ Λ T := by
  intro h h1 t ht
  have Λ0 := hΛ.pos
  have tl : Λ * t ≤ log 2 := (mul_le_mul_of_nonneg_left ht.2 Λ0.le).trans hT
  have t1 : Λ * t < 1 := by linarith [log_two_lt_d9]
  have dot : ∀ r, |r ⬝ᵥ h| ≤ (fallOf D).reach θ r := fun r => by have := (fallOf D).dot_le_reach hH r h; rwa [h1, mul_one] at this
  have hh0 : |h 0| ≤ sigmaB D θ * θ 0 := by
    have := dot (Pi.single 0 1)
    rw [reach_b, single_dotProduct, one_mul] at this
    rw [sigmaB, div_mul_cancel₀ _ hb.ne']; exact this
  have ho : ∀ x z, |odds h x z| ≤ kappa D θ x z := fun x z => by rw [← oddsVec_dot]; exact dot _
  -- the share by which `b` changes, up to `s ≤ t`
  have share : ∀ s ∈ Icc 0 t, |s * h 0 / θ 0| ≤ sigmaB D θ * s := fun s hs => by
    rw [abs_div, abs_mul, abs_of_nonneg hs.1, abs_of_pos hb, div_le_iff₀ hb]
    calc s * |h 0| ≤ s * (sigmaB D θ * θ 0) := mul_le_mul_of_nonneg_left hh0 hs.1
      _ = _ := by ring
  have half : ∀ s ∈ Icc 0 t, sigmaB D θ * s ≤ Λ * t / 2 := fun s hs => by
    have := mul_le_mul_of_nonneg_right hΛ.spread hs.1
    have := mul_le_mul_of_nonneg_left hs.2 Λ0.le
    linarith
  have bs : ∀ s ∈ Icc 0 t, 0 < (θ + s • h) 0 := fun s hs => by
    have e : (θ + s • h) 0 = θ 0 * (1 + s * h 0 / θ 0) := by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; field_simp
    rw [e]
    have := (abs_le.1 (share s hs)).1
    exact mul_pos hb (by linarith [half s hs])
  have tt : t ∈ Icc 0 t := ⟨ht.1, le_rfl⟩
  refine ⟨(dom_iff D _).2 (bs t tt), ?_⟩
  rw [fall_quad]
  have one : ∑ i, (D i).n * rowBend (D i) θ h = 1 := by
    rw [← fall_quad]
    have := (fallOf D).len_sq hH h
    rw [h1, one_pow] at this; exact this.symm
  rw [← mul_one (exp _), ← one, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [mul_left_comm]
  refine mul_le_mul_of_nonneg_left ?_ (hD i).1.le
  have hrow := hΛ.rows i
  have hr := (hD i).2
  have nn : ∀ c : ℝ, 0 ≤ c → exp (-c) ≤ 1 := fun c hc => exp_le_one_iff.2 (by linarith)
  have line : ∀ x, odds (θ + t • h) x (D i).z = odds θ x (D i).z + t * odds h x (D i).z := fun x => by
    rw [← oddsVec_dot, ← oddsVec_dot, ← oddsVec_dot, NormalDirectSteps.dot_line]
  have look : ∀ x v d : ℝ, |d| ≤ |odds h x (D i).z| * t → kappa D θ x (D i).z * max 1 (left v + 1 / 2) ≤ Λ → exp (-(Λ * t)) * psiBend v ≤ psiBend (v + d) := fun x v d hd hk => by
    have k0 : 0 ≤ kappa D θ x (D i).z := (fallOf D).reach_nonneg _ _
    have a : |d| ≤ kappa D θ x (D i).z * t := hd.trans (mul_le_mul_of_nonneg_right (ho x _) ht.1)
    have b : kappa D θ x (D i).z ≤ Λ := (le_mul_of_one_le_right k0 (le_max_left _ _)).trans hk
    have c := psiBend_slow v d (a.trans ((mul_le_mul_of_nonneg_right b ht.1).trans t1.le))
    refine le_trans (mul_le_mul_of_nonneg_right (exp_le_exp.2 (neg_le_neg ?_)) (psiBend_pos v).le) c
    have m0 : 0 ≤ left v + 1 / 2 := by linarith [left_pos v]
    calc |d| * (left v + 1 / 2) ≤ kappa D θ x (D i).z * t * max 1 (left v + 1 / 2) := mul_le_mul a (le_max_right _ _) m0 (mul_nonneg k0 ht.1)
      _ = kappa D θ x (D i).z * max 1 (left v + 1 / 2) * t := by ring
      _ ≤ Λ * t := mul_le_mul_of_nonneg_right hk ht.1
  simp only [rowBend]
  cases hs : (D i).seen <;> simp only [hs] at hrow hr ⊢
  · rename_i x
    have e : (θ + t • h) 0 = θ 0 * (1 + t * h 0 / θ 0) := by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; field_simp
    set w := t * h 0 / θ 0 with hw
    have a1 := share t tt
    have a2 := half t tt
    have p1 : 0 < 1 + w := by linarith [(abs_le.1 a1).1]
    -- `(1 + w)^(-2) ≥ e^(-2 |w|)`
    have k : exp (-(Λ * t)) ≤ (1 + w)⁻¹ ^ 2 := by
      have b1 : 1 + w ≤ exp (Λ * t / 2) := by linarith [add_one_le_exp (Λ * t / 2), (abs_le.1 a1).2]
      have b2 : (exp (Λ * t / 2))⁻¹ ≤ (1 + w)⁻¹ := inv_anti₀ p1 b1
      have b3 := pow_le_pow_left₀ (by positivity) b2 2
      refine le_trans (le_of_eq ?_) b3
      rw [← Real.exp_neg, ← Real.exp_nat_mul]; congr 1; push_cast; ring
    rw [e, mul_inv, mul_pow, mul_add]
    refine add_le_add (mul_le_of_le_one_left (sq_nonneg _) (nn _ (mul_nonneg Λ0.le ht.1))) ?_
    calc exp (-(Λ * t)) * ((θ 0)⁻¹ ^ 2 * h 0 ^ 2) ≤ (1 + w)⁻¹ ^ 2 * ((θ 0)⁻¹ ^ 2 * h 0 ^ 2) := mul_le_mul_of_nonneg_right k (by positivity)
      _ = _ := by ring
  · rename_i x
    rw [line, neg_add, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right (look x _ _ (by rw [abs_neg, abs_mul, abs_of_nonneg ht.1, mul_comm]) hrow) (sq_nonneg _)
  · rename_i x
    rw [line, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right (look x _ _ (by rw [abs_mul, abs_of_nonneg ht.1, mul_comm]) hrow) (sq_nonneg _)
  · rename_i x y
    have gap : |odds h y (D i).z - odds h x (D i).z| ≤ θ 0 * (y - x) * sigmaB D θ := by
      rw [odds_sub, abs_mul, abs_of_pos (sub_pos.2 hr)]
      calc |h 0| * (y - x) ≤ sigmaB D θ * θ 0 * (y - x) := mul_le_mul_of_nonneg_right hh0 (sub_pos.2 hr).le
        _ = _ := by ring
    have apart : ∀ s ∈ Icc 0 t, odds θ x (D i).z + s * odds h x (D i).z < odds θ y (D i).z + s * odds h y (D i).z := fun s hs => by
      have := odds_lt (bs s hs) hr (D i).z
      rwa [← oddsVec_dot, ← oddsVec_dot, NormalDirectSteps.dot_line, NormalDirectSteps.dot_line, oddsVec_dot, oddsVec_dot, oddsVec_dot, oddsVec_dot] at this
    obtain ⟨q1, q2, q3⟩ := normal_range_slow (M := Λ / 12) (by positivity) hrow (ho x _) (ho y _) gap ht.1 (by linarith) apart
    simp only [zero_mul, add_zero] at q1 q2 q3
    have le : exp (-(Λ * t)) ≤ exp (-(5 * (Λ / 12) * t)) := exp_le_exp.2 (by nlinarith [mul_nonneg Λ0.le ht.1])
    have l := odds_lt hb hr (D i).z
    have w1 := mul_pos (p1_pos l) (e1_pos l)
    have w2 := mul_pos (p2_pos l) (e2_pos l)
    have w3 := mul_pos (p1_pos l) (p2_pos l)
    have fold : ∀ w w' c : ℝ, 0 < w → exp (-(5 * (Λ / 12) * t)) * w ≤ w' → exp (-(Λ * t)) * (w * c ^ 2) ≤ w' * c ^ 2 := fun w w' c hw h' => by
      rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_right le hw.le).trans h') (sq_nonneg _)
    rw [line, line, gapBend, gapBend, mul_add, mul_add]
    exact add_le_add (add_le_add (fold _ _ _ w1 q1) (fold _ _ _ w2 q2)) ((le_of_eq (by ring)).trans (fold _ _ _ w3 q3))

/-- `λ`. -/
noncomputable def normDec (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ := (fallOf D).dec θ

/-- The gap of Theorem 3: `(u + (1 - u) log(1 - u)) / Λ²` with `u = λ Λ`. -/
noncomputable def gapOf (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) (Λ : ℝ) : ℝ := offBy (normDec D θ * Λ) / Λ ^ 2

lemma look_of_covers (hD : ∀ i, (D i).Legal) (hb : 0 < θ 0) (hH : ((fallOf D).H θ).PosDef) {Λ : ℝ} (hΛ : Covers D θ Λ) (hu : normDec D θ * Λ ≤ 1 / 2) :
    ∃ θs, (fallOf D).Lowest θs ∧ (∀ θ', (fallOf D).Lowest θ' → θ' = θs) ∧ (fallOf D).G θ - (fallOf D).G θs ≤ gapOf D θ Λ ∧ (fallOf D).len θ (θs - θ) ≤ -log (1 - normDec D θ * Λ) / Λ := by
  refine (fallOf_smooth hD (determine_of_posDef hH)).fall_look ((dom_iff D θ).2 hb) hΛ.pos hu (slow_of_covers hD hb hH hΛ ?_)
  rw [Fall.far, mul_div_cancel₀ _ hΛ.pos.ne']
  have : log (1 / 2) ≤ log (1 - (fallOf D).dec θ * Λ) := log_le_log (by norm_num) (by unfold normDec at hu; linarith)
  rw [one_div, log_inv] at this; linarith

/-- **Theorem 3** of normal_direct.rst. One look at `θ`, `b > 0`. If the matrix of second slopes is positive definite there and `u = λ Λ ≤ 1/2`, then there is a best Normal, one only; the log-likelihood at `θ` is below its by at most `(u + (1 - u) log(1 - u)) / Λ²`; and in the lengths `√(h'Hh)` it is
at most `-log(1 - u) / Λ` away. -/
theorem normal_verified (hD : ∀ i, (D i).Legal) (hb : 0 < θ 0) (hH : ((fallOf D).H θ).PosDef) {Λ : ℝ} (hΛ : Covers D θ Λ) (hu : normDec D θ * Λ ≤ 1 / 2) :
    ∃ s k, IsNormBest D s k ∧ (∀ s' k', IsNormBest D s' k' → s' = s ∧ k' = k) ∧
      0 ≤ normLik D s k - lineNormLik D θ ∧ normLik D s k - lineNormLik D θ ≤ gapOf D θ Λ ∧
        √((toLine s k - θ) ⬝ᵥ ((fallOf D).H θ *ᵥ (toLine s k - θ))) ≤ -log (1 - normDec D θ * Λ) / Λ := by
  obtain ⟨t, low, uniq, h1, h2⟩ := look_of_covers hD hb hH hΛ hu
  have ht := (dom_iff D t).1 low.1
  have es := toLine_surj ht
  have pos : 0 < 1 / t 0 := by positivity
  have best : IsNormBest D (1 / t 0) (-t 1 / t 0, fun i => -t i.succ.succ / t 0) := (normal_best_iff_lowest pos _).2 (by rwa [es])
  have el := lineNormLik_toLine D pos (-t 1 / t 0, fun i : Fin p => -t i.succ.succ / t 0)
  rw [es, lineNormLik_eq ht] at el
  refine ⟨_, _, best, fun s' k' h' => ?_, ?_, ?_, ?_⟩
  · refine LS.toLine_inj h'.1 pos ?_
    rw [uniq _ ((normal_best_iff_lowest h'.1 k').1 h'), es]
  · rw [← el, lineNormLik_eq hb]; linarith [low.2 θ ((dom_iff D θ).2 hb)]
  · rw [← el, lineNormLik_eq hb]; linarith
  · rw [es]; exact h2

/-! ## Corollary 1 -/

/-- The row `row'` is `row`, or `row` is a unit that failed between two ages and `row'` takes it as still running at the first, or as failed by the second. -/
def Loosened (row row' : SeenRow p) : Prop :=
  row' = row ∨ ∃ x y, row.seen = .failedBetween x y ∧ (row' = { row with seen := .running x } ∨ row' = { row with seen := .failedBy y })

lemma loosened_le {row row' : SeenRow p} (h : Loosened row row') (hr : row.Legal) (hb : 0 < θ 0) : rowVal row' θ ≤ rowVal row θ ∧ NormalDirectRows.rowConst row' = NormalDirectRows.rowConst row ∧ row'.n = row.n ∧ row'.Legal := by
  rcases h with rfl | ⟨x, y, hs, h⟩
  · exact ⟨le_rfl, rfl, rfl, hr⟩
  obtain ⟨seen, n, z⟩ := row
  obtain rfl : seen = .failedBetween x y := hs
  have l := odds_lt hb hr.2 z
  have hA := allArea_pos
  have P := div_pos (mass_pos l) hA
  rcases h with rfl | rfl
  · refine ⟨?_, rfl, rfl, hr.1, trivial⟩
    show psi _ ≤ gapVal _ _
    refine neg_le_neg (log_le_log P (div_le_div_of_nonneg_right ?_ hA.le))
    rw [mass, area_neg]; linarith [area_lt_all (odds θ y z)]
  · refine ⟨?_, rfl, rfl, hr.1, trivial⟩
    show psi _ ≤ gapVal _ _
    refine neg_le_neg (log_le_log P (div_le_div_of_nonneg_right ?_ hA.le))
    rw [mass]; linarith [area_pos (odds θ x z)]

/-- **Corollary 1** of normal_direct.rst. `D'` has some units that failed between two ages taken as still running at the first, or as failed by the second. If Theorem 3 holds for `D'` at `θ`, with the gap `g`, then there is a best Normal for `D`, and the log-likelihood at `θ` is below its by at most `g + δ`,
where `δ ≥ 0` is what the two log-likelihoods differ by at `θ`. -/
theorem normal_verified_far {D' : ι → SeenRow p} (hD : ∀ i, (D i).Legal) (hl : ∀ i, Loosened (D i) (D' i)) (hb : 0 < θ 0) (hH : ((fallOf D').H θ).PosDef) {Λ : ℝ} (hΛ : Covers D' θ Λ) (hu : normDec D' θ * Λ ≤ 1 / 2) :
    0 ≤ lineNormLik D' θ - lineNormLik D θ ∧ ∃ s k, IsNormBest D s k ∧ normLik D s k ≤ lineNormLik D θ + gapOf D' θ Λ + (lineNormLik D' θ - lineNormLik D θ) := by
  have hD' : ∀ i, (D' i).Legal := fun i => (loosened_le (hl i) (hD i) hb).2.2.2
  have le : ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → (fallOf D').G θ ≤ (fallOf D).G θ := fun θ hθ => Finset.sum_le_sum fun i _ => by
    obtain ⟨a, -, c, -⟩ := loosened_le (hl i) (hD i) hθ
    rw [c]; exact mul_le_mul_of_nonneg_left a (hD i).1.le
  have con : ∑ i, (D' i).n * NormalDirectRows.rowConst (D' i) = ∑ i, (D i).n * NormalDirectRows.rowConst (D i) := Finset.sum_congr rfl fun i _ => by
    obtain ⟨-, b, c, -⟩ := loosened_le (hl i) (hD i) hb
    rw [b, c]
  obtain ⟨t, low, -, gap, -⟩ := look_of_covers hD' hb hH hΛ hu
  have e1 := lineNormLik_eq (D := D) hb
  have e2 := lineNormLik_eq (D := D') hb
  rw [con] at e2
  have hS' := fallOf_smooth hD' (determine_of_posDef hH)
  -- a lowest point of `F`
  obtain ⟨θs, hs⟩ : ∃ θs, (fallOf D).Lowest θs := by
    by_cases hE : ∃ i, (D i).Ended
    · obtain ⟨R, hR⟩ := hS'.bounded_sublevel low ((fallOf D).G θ)
      obtain ⟨δ, hδ, near⟩ := fallOf_wall hD hE trivial R ((fallOf D).G θ)
      have ev : ∀ θ, (fallOf D).v ⬝ᵥ θ = θ 0 := fun θ => by simp [fallOf]
      let Q : Set (Fin (p + 2) → ℝ) := Metric.closedBall 0 R ∩ {θ | δ ≤ θ 0}
      have hQ : IsCompact Q := (isCompact_closedBall _ _).inter_right (isClosed_le continuous_const (continuous_apply 0))
      have cG : ContinuousOn (fallOf D).G Q := fun θ hθ =>
        (tendsto_finsetSum _ fun i _ => ((row_cont (hD i) (hδ.trans_le hθ.2)).const_mul (D i).n)).mono_left nhdsWithin_le_nhds
      have mem : ∀ θ', 0 < θ' 0 → (fallOf D).G θ' ≤ (fallOf D).G θ → θ' ∈ Q := fun θ' h' hle => by
        have n := hR θ' ((dom_iff D' θ').2 h') ((le θ' h').trans hle)
        have := near θ' ((dom_iff D θ').2 h') n hle
        rw [ev] at this
        exact ⟨mem_closedBall_zero_iff.2 n, this⟩
      obtain ⟨q, hq, hmin⟩ := hQ.exists_isMinOn ⟨θ, mem θ hb le_rfl⟩ cG
      refine ⟨q, (dom_iff D q).2 (hδ.trans_le hq.2), fun θ' h' => ?_⟩
      rcases le_total ((fallOf D).G θ') ((fallOf D).G θ) with h1 | h1
      · exact hmin (mem θ' ((dom_iff D θ').1 h') h1)
      · exact (hmin (mem θ hb le_rfl) : _ ≤ _).trans h1
    · -- then no row was changed
      have : D' = D := funext fun i => by
        rcases hl i with h | ⟨x, y, h, -⟩
        · exact h
        · exact absurd ⟨i, by simp [SeenRow.Ended, h]⟩ hE
      exact ⟨t, this ▸ low⟩
  have hs0 := (dom_iff D θs).1 hs.1
  obtain ⟨s, k, hk⟩ := normal_exists_best_iff.2 ⟨θs, hs⟩
  refine ⟨by linarith [le θ hb], s, k, hk, ?_⟩
  have pos := toLine_pos hk.1 k
  rw [← lineNormLik_toLine D hk.1, lineNormLik_eq pos, e1, e2]
  have a := low.2 _ ((dom_iff D' _).2 pos)
  have b := le _ pos
  linarith

/-! ## The LogNormal -/

/-- The log-likelihood of the LogNormal: the log of the age is normal. -/
noncomputable def lognormLik (D : ι → SeenRow p) (s : ℝ) (k : ℝ × (Fin p → ℝ)) : ℝ :=
  ∑ i, (D i).n * log (seenChance (fun x => normalChance (k.1 + k.2 ⬝ᵥ (D i).z) s ⊥ (log x : ℝ)) (fun x => normalDens (k.1 + k.2 ⬝ᵥ (D i).z) s (log x) / x) (D i).seen)

/-- It is that of the Normal on the logs of the ages, less what does not hang on the parameters. -/
theorem lognormLik_eq (hp : ∀ i, (D i).AgesPos) {s : ℝ} (hs : 0 < s) (k : ℝ × (Fin p → ℝ)) : lognormLik D s k = normLik (onLog D) s k - logAges D := by
  rw [lognormLik, normLik, logAges, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  show _ = (D i).n * _ - (D i).n * _
  rw [← mul_sub]
  have h2 := hp i
  simp only [SeenRow.AgesPos] at h2
  simp only [onLog]
  congr 1
  cases hs' : (D i).seen <;> simp only [hs', seenOnLog, seenChance] at h2 ⊢
  · rw [log_div (normalDens_pos hs _).ne' h2.ne']
  all_goals ring

/-- `(s, k)` is a best LogNormal. -/
def IsLognormBest (D : ι → SeenRow p) (s : ℝ) (k : ℝ × (Fin p → ℝ)) : Prop := 0 < s ∧ ∀ s' k', 0 < s' → lognormLik D s' k' ≤ lognormLik D s k

/-- The best LogNormal is the best Normal of the logs of the ages. -/
theorem lognormal_best_of_logs (hp : ∀ i, (D i).AgesPos) {s : ℝ} (hs : 0 < s) (k : ℝ × (Fin p → ℝ)) : IsLognormBest D s k ↔ IsNormBest (onLog D) s k := by
  refine and_congr_right fun _ => forall₂_congr fun s' k' => forall_congr' fun hs' => ?_
  rw [lognormLik_eq hp hs', lognormLik_eq hp hs, sub_le_sub_iff_right]

/-- **Theorem 1** of normal_direct.rst for the LogNormal: one best answer at most. -/
theorem lognormal_one_best (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) (hd : RowsDetermine (onLog D)) {s s' : ℝ} {k k' : ℝ × (Fin p → ℝ)} (h : IsLognormBest D s k) (h' : IsLognormBest D s' k') : s = s' ∧ k = k' :=
  normal_one_best (onLog_legal hD hp) hd ((lognormal_best_of_logs hp h.1 k).1 h) ((lognormal_best_of_logs hp h'.1 k').1 h')

/-- **Theorem 2** of normal_direct.rst for the LogNormal: the same steps, on the logs of the ages. -/
theorem lognormal_newton (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) (hd : RowsDetermine (onLog D)) (hE : ∃ i, (D i).Ended) {s : ℝ} {k : ℝ × (Fin p → ℝ)} (hbest : IsLognormBest D s k)
    {θ0 : Fin (p + 2) → ℝ} (h0 : 0 < θ0 0) :
    (∀ i, 0 < (normNewton (onLog D))^[i] θ0 0) ∧ Tendsto (fun i => (normNewton (onLog D))^[i] θ0) atTop (𝓝 (toLine s k)) ∧
      ∃ C N, ∀ i ≥ N, (fallOf (onLog D)).stepLen ((normNewton (onLog D))^[i] θ0) = 1 ∧
        ‖(normNewton (onLog D))^[i + 1] θ0 - toLine s k‖ ≤ C * ‖(normNewton (onLog D))^[i] θ0 - toLine s k‖ ^ 2 :=
  normal_newton (onLog_legal hD hp) hd (LS.ended_onLog.2 hE) ((lognormal_best_of_logs hp hbest.1 k).1 hbest) h0

/-- **Theorem 3** of normal_direct.rst for the LogNormal, at the spread `s` and the mean `k` of the log. -/
theorem lognormal_verified (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) {s : ℝ} (hs : 0 < s) (k : ℝ × (Fin p → ℝ)) (hθ : θ = toLine s k) (hH : ((fallOf (onLog D)).H θ).PosDef) {Λ : ℝ}
    (hΛ : Covers (onLog D) θ Λ) (hu : normDec (onLog D) θ * Λ ≤ 1 / 2) :
    ∃ s' k', IsLognormBest D s' k' ∧ (∀ s'' k'', IsLognormBest D s'' k'' → s'' = s' ∧ k'' = k') ∧
      0 ≤ lognormLik D s' k' - lognormLik D s k ∧ lognormLik D s' k' - lognormLik D s k ≤ gapOf (onLog D) θ Λ ∧
        √((toLine s' k' - θ) ⬝ᵥ ((fallOf (onLog D)).H θ *ᵥ (toLine s' k' - θ))) ≤ -log (1 - normDec (onLog D) θ * Λ) / Λ := by
  obtain ⟨s', k', h1, h2, h3, h4, h5⟩ := normal_verified (onLog_legal hD hp) (hθ ▸ toLine_pos hs k) hH hΛ hu
  have e : lineNormLik (onLog D) θ = normLik (onLog D) s k := by rw [hθ]; exact lineNormLik_toLine _ hs k
  have d : lognormLik D s' k' - lognormLik D s k = normLik (onLog D) s' k' - lineNormLik (onLog D) θ := by
    rw [lognormLik_eq hp h1.1, lognormLik_eq hp hs, e]; ring
  exact ⟨s', k', (lognormal_best_of_logs hp h1.1 k').2 h1, fun s'' k'' h => h2 _ _ ((lognormal_best_of_logs hp h.1 k'').1 h), by rw [d]; exact h3, by rw [d]; exact h4, h5⟩

/-- **Corollary 1** of normal_direct.rst for the LogNormal. `D'` are the rows on the logs of the ages, loosened. -/
theorem lognormal_verified_far {D' : ι → SeenRow p} (hD : ∀ i, (D i).Legal) (hp : ∀ i, (D i).AgesPos) (hl : ∀ i, Loosened (onLog D i) (D' i)) {s : ℝ} (hs : 0 < s) (k : ℝ × (Fin p → ℝ)) (hθ : θ = toLine s k)
    (hH : ((fallOf D').H θ).PosDef) {Λ : ℝ} (hΛ : Covers D' θ Λ) (hu : normDec D' θ * Λ ≤ 1 / 2) :
    0 ≤ lineNormLik D' θ - lineNormLik (onLog D) θ ∧ ∃ s' k', IsLognormBest D s' k' ∧ lognormLik D s' k' ≤ lognormLik D s k + gapOf D' θ Λ + (lineNormLik D' θ - lineNormLik (onLog D) θ) := by
  obtain ⟨h0, s', k', h1, h2⟩ := normal_verified_far (onLog_legal hD hp) hl (hθ ▸ toLine_pos hs k) hH hΛ hu
  have e : lineNormLik (onLog D) θ = normLik (onLog D) s k := by rw [hθ]; exact lineNormLik_toLine _ hs k
  refine ⟨h0, s', k', (lognormal_best_of_logs hp h1.1 k').2 h1, ?_⟩
  rw [lognormLik_eq hp h1.1, lognormLik_eq hp hs, ← e]; linarith

end Surpyval.NormalDirectVerified

#print axioms Surpyval.NormalDirectVerified.normal_newton
#print axioms Surpyval.NormalDirectVerified.normal_verified
#print axioms Surpyval.NormalDirectVerified.normal_verified_far
#print axioms Surpyval.NormalDirectVerified.lognormLik_eq
#print axioms Surpyval.NormalDirectVerified.lognormal_best_of_logs
#print axioms Surpyval.NormalDirectVerified.lognormal_one_best
#print axioms Surpyval.NormalDirectVerified.lognormal_newton
#print axioms Surpyval.NormalDirectVerified.lognormal_verified
#print axioms Surpyval.NormalDirectVerified.lognormal_verified_far
