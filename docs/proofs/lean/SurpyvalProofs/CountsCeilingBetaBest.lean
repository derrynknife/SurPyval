import SurpyvalProofs.CountsCeilingBeta

/-!
# The ceiling over a BetaGeometric

**Theorem 15b** of `docs/proofs/counts.rst`: `betaGeo_ceiling`. Ranges of `θ` from 0 to 1 and of `φ = 1 / θ` from `φ*` to 1 have the ceiling of Theorem 15 with the page's `K` (`CountsCeilingBeta.lean`); below `φ*` a unit fails on its first trial or hardly ever (`near_row`). The page's limits for the best `pi`
are `betaGeo_best_below` and `betaGeo_best_above`; what the code works out next to `φ = 0` is `betaGeo_near_late` and `betaGeo_near_early`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsCeilingBetaBest

open CountsDefinitions CountsTrials CountsBetaExists CountsBetaPeak CountsLaws CountsMembers CountsChord CountsCeilingBeta

variable {rows : List Row}

/-! ## The best `pi` -/

/-- `pi` is the best at `θ`, and the only one. -/
def BestPi (rows : List Row) (θ pi : ℝ) : Prop := pi ∈ Ioo (0:ℝ) 1 ∧ ∀ q ∈ Ioo (0:ℝ) 1, q ≠ pi → logLik rows (betaGeo q θ) < logLik rows (betaGeo pi θ)

/-- 1 if the unit is known to have failed. -/
noncomputable def gone (r : Row) : ℝ := if r.b = ⊤ then 0 else 1

/-- The last trial on which it can have failed, or the end of what is known. -/
noncomputable def lastTrial (r : Row) : ℕ := if r.b = ⊤ then r.s else r.b.toNat

/-- One row at two chances `p` and `q`: with `m` the first trial on which its unit can have failed if `q ≤ p`, and the last if `p ≤ q`. -/
lemma row_ratio {θ p q : ℝ} (ht : 0 ≤ θ) (hp : p ∈ Ioo (0:ℝ) 1) (hq : q ∈ Ioo (0:ℝ) 1) {r : Row} (hr : r.Legal) {m : ℕ} (hm : (q ≤ p ∧ m = r.s) ∨ (p ≤ q ∧ m = lastTrial r)) :
    log (known (passes p θ) r) - log (known (passes q θ) r) ≤ (p - q) * (gone r / q - ∑ j ∈ Finset.Ico r.e m, 1 / (1 - q + j * θ)) := by
  have pp := fun j => passes_pos hp.2 ht j
  have pq := fun j => passes_pos hq.2 ht j
  have kp := known_pos pp (fun j => passes_lt_one hp.1 ht j) hr
  have kq := known_pos pq (fun j => passes_lt_one hq.1 ht j) hr
  set G : ℕ → ℝ := fun i => ∏ j ∈ Finset.Ico r.e i, (passes p θ j / passes q θ j) with hG
  have Gp : ∀ i, 0 < G i := fun i => Finset.prod_pos fun j _ => div_pos (pp j) (pq j)
  have split : ∀ i, ∏ j ∈ Finset.Ico r.e i, passes p θ j = G i * ∏ j ∈ Finset.Ico r.e i, passes q θ j := fun i => by
    rw [hG, ← Finset.prod_mul_distrib]; exact Finset.prod_congr rfl fun j _ => (div_mul_cancel₀ _ (pq j).ne').symm
  -- the log of `G` against a sum
  have den : ∀ j : ℕ, 0 < 1 - q + j * θ := fun j => by have : 0 ≤ (j:ℝ) * θ := by positivity
                                                       linarith [hq.2]
  have lG : log (G m) ≤ (p - q) * -∑ j ∈ Finset.Ico r.e m, 1 / (1 - q + j * θ) := by
    rw [hG, log_prod fun j _ => (div_pos (pp j) (pq j)).ne', ← Finset.sum_neg_distrib, Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => (log_le_sub_one_of_pos (div_pos (pp j) (pq j))).trans (le_of_eq ?_)
    have := (den j).ne'
    have h1 : (1 + (j:ℝ) * θ) ≠ 0 := by positivity
    rw [passes, passes]; field_simp; ring
  by_cases hb : r.b = ⊤
  · -- still running
    have ms : m = r.s := by rcases hm with ⟨-, h⟩ | ⟨-, h⟩ <;> simp [h, lastTrial, hb]
    have e : known (passes p θ) r = G m * known (passes q θ) r := by simp only [known, hb, ite_true, mul_one]; rw [ms]; exact split _
    rw [e, log_mul (Gp m).ne' kq.ne', gone, ite_eq_left hb]
    simp only [zero_div, zero_sub]; linarith
  · have o := row_order hr hb
    have grow : ∀ i ∈ Finset.Icc r.s r.b.toNat, G i ≤ G m := fun i hi => by
      obtain ⟨i1, i2⟩ := Finset.mem_Icc.1 hi
      rcases hm with ⟨h, e⟩ | ⟨h, e⟩
      · rw [e, hG]; simp only
        rw [← Finset.prod_Ico_consecutive _ hr.start i1]
        refine mul_le_of_le_one_right (Gp r.s).le (Finset.prod_le_one₀ (fun j _ => (div_pos (pp j) (pq j)).le) fun j _ => ?_)
        rw [div_le_one (pq j)]; exact passes_antitone ht j h
      · have e' : m = r.b.toNat := by rw [e, lastTrial, ite_eq_right hb]
        rw [e', hG]; simp only
        rw [← Finset.prod_Ico_consecutive _ (hr.start.trans i1) i2]
        refine le_mul_of_one_le_right (Gp i).le ?_
        have : ∀ A : Finset ℕ, 1 ≤ ∏ j ∈ A, (passes p θ j / passes q θ j) := fun A => by
          classical
          induction A using Finset.induction_on with
          | empty => simp
          | insert a A ha ih =>
            rw [Finset.prod_insert ha]
            have h1 : 1 ≤ passes p θ a / passes q θ a := by rw [one_le_div (pq a)]; exact passes_antitone ht a h
            nlinarith
        exact this _
    have le : known (passes p θ) r ≤ p / q * G m * known (passes q θ) r := by
      rw [known_sum _ hr hb, known_sum _ hr hb, Finset.mul_sum]
      refine Finset.sum_le_sum fun i hi => ?_
      have d : 0 < 1 + (i:ℝ) * θ := by positivity
      have Q : 0 < ∏ j ∈ Finset.Ico r.e i, passes q θ j := Finset.prod_pos fun j _ => pq j
      rw [split i, one_sub_passes ht, one_sub_passes ht]
      have e : p / q * G m * ((∏ j ∈ Finset.Ico r.e i, passes q θ j) * (q / (1 + i * θ))) = G m * ((∏ j ∈ Finset.Ico r.e i, passes q θ j) * (p / (1 + i * θ))) := by have := hq.1.ne'; field_simp
      rw [e, mul_assoc]
      exact mul_le_mul_of_nonneg_right (grow i hi) (mul_pos Q (div_pos hp.1 d)).le
    have k := log_le_log kp le
    rw [log_mul (mul_pos (div_pos hp.1 hq.1) (Gp m)).ne' kq.ne', log_mul (div_pos hp.1 hq.1).ne' (Gp m).ne'] at k
    have c := log_le_sub_one_of_pos (div_pos hp.1 hq.1)
    have e : p / q - 1 = (p - q) * (1 / q) := by have := hq.1.ne'; field_simp
    rw [gone, ite_eq_right hb]
    rw [e] at c
    linarith

/-- The weight that failed. -/
noncomputable def goneWeight (rows : List Row) : ℝ := (rows.map fun r => r.n * gone r).sum

/-- The page's `∑ U_j / (1 - pi + j θ)`, with the trials passed for certain; with `lastTrial` in the place of `s`, those that may have been passed. -/
noncomputable def passedSum (rows : List Row) (m : Row → ℕ) (pi θ : ℝ) : ℝ := (rows.map fun r => r.n * ∑ j ∈ Finset.Ico r.e (m r), 1 / (1 - pi + j * θ)).sum

lemma all_ratio (hr : Late rows) {θ p q : ℝ} (ht : 0 ≤ θ) (hp : p ∈ Ioo (0:ℝ) 1) (hq : q ∈ Ioo (0:ℝ) 1) {m : Row → ℕ} (hm : (q ≤ p ∧ m = Row.s) ∨ (p ≤ q ∧ m = lastTrial)) :
    logLik rows (betaGeo p θ) - logLik rows (betaGeo q θ) ≤ (p - q) * (goneWeight rows / q - passedSum rows m q θ) := by
  rw [logLik_known hr ht hp, logLik_known hr ht hq]
  have gen : ∀ k : List Row, (∀ r ∈ k, r.Legal) → (k.map fun r => r.n * logKnown θ r p).sum - (k.map fun r => r.n * logKnown θ r q).sum ≤ (p - q) * (goneWeight k / q - passedSum k m q θ) := by
    intro k
    induction k with
    | nil => intro _; simp [goneWeight, passedSum]
    | cons r k ih =>
      intro hk
      have a := ih fun r' h => hk r' (by simp [h])
      have hr' := hk r (by simp)
      have b := mul_le_mul_of_nonneg_left (row_ratio ht hp hq hr' (m := m r) (by rcases hm with ⟨h, e⟩ | ⟨h, e⟩ <;> simp [h, e])) hr'.weight.le
      simp only [goneWeight, passedSum, List.map_cons, List.sum_cons, logKnown] at a b ⊢
      have e : (p - q) * ((r.n * gone r + (k.map fun r => r.n * gone r).sum) / q - (r.n * ∑ j ∈ Finset.Ico r.e (m r), 1 / (1 - q + ↑j * θ) + (k.map fun r => r.n * ∑ j ∈ Finset.Ico r.e (m r), 1 / (1 - q + ↑j * θ)).sum)) =
          r.n * ((p - q) * (gone r / q - ∑ j ∈ Finset.Ico r.e (m r), 1 / (1 - q + ↑j * θ))) + (p - q) * ((k.map fun r => r.n * gone r).sum / q - (k.map fun r => r.n * ∑ j ∈ Finset.Ico r.e (m r), 1 / (1 - q + ↑j * θ)).sum) := by ring
      rw [e]; linarith
  exact gen rows hr.legal

lemma passedSum_anti (hr : Late rows) (m : Row → ℕ) {pi θ θ' : ℝ} (h1 : pi < 1) (h0 : 0 ≤ θ) (h : θ ≤ θ') : passedSum rows m pi θ' ≤ passedSum rows m pi θ := by
  refine List.sum_le_sum fun r hr' => mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => ?_) (hr.legal r hr').weight.le
  have a : 0 ≤ (j:ℝ) * θ := by positivity
  exact div_le_div_of_nonneg_left zero_le_one (by linarith) (by linarith [mul_le_mul_of_nonneg_left h (Nat.cast_nonneg (α := ℝ) j)])

/-- **Theorem 15b** of counts.rst, *the best* `pi`, from above. If `F / hi ≤ ∑ U_j / (1 - hi + j θ₁)`, no best `pi` at a `θ` up to `θ₁` is above `hi`. -/
theorem betaGeo_best_below (hr : Late rows) {hi θ₁ : ℝ} (hh : hi ∈ Ioo (0:ℝ) 1) (h : goneWeight rows / hi ≤ passedSum rows Row.s hi θ₁) {θ pi : ℝ} (h0 : 0 ≤ θ) (h1 : θ ≤ θ₁) (hpi : BestPi rows θ pi) : pi ≤ hi := by
  by_contra c
  rw [not_le] at c
  have a := all_ratio hr h0 hpi.1 hh (Or.inl ⟨c.le, rfl⟩)
  have b := hpi.2 hi hh c.ne
  have d := passedSum_anti hr Row.s hh.2 h0 h1
  have : (pi - hi) * (goneWeight rows / hi - passedSum rows Row.s hi θ) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)
  linarith

/-- The same from below, with the latest trials: if `∑ V_j / (1 - lo + j θ₀) ≤ F / lo`, no best `pi` at a `θ` from `θ₀` on is below `lo`. -/
theorem betaGeo_best_above (hr : Late rows) {lo θ₀ : ℝ} (hl : lo ∈ Ioo (0:ℝ) 1) (h : passedSum rows lastTrial lo θ₀ ≤ goneWeight rows / lo) {θ pi : ℝ} (h0 : 0 ≤ θ₀) (h1 : θ₀ ≤ θ) (hpi : BestPi rows θ pi) : lo ≤ pi := by
  by_contra c
  rw [not_le] at c
  have a := all_ratio hr (h0.trans h1) hpi.1 hl (Or.inr ⟨c.le, rfl⟩)
  have b := hpi.2 lo hl c.ne'
  have d := passedSum_anti hr lastTrial hl.2 h0 h1
  have : (pi - lo) * (goneWeight rows / lo - passedSum rows lastTrial lo θ) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
  linarith

/-! ## A range -/

/-- The ceiling of Theorem 15 for one function. -/
lemma under_ceiling {f : ℝ → ℝ} {x₀ x₁ A B K : ℝ} (hK : 0 ≤ K) (h : ConvexOn ℝ (Icc x₀ x₁) fun x => f x + K / 2 * x ^ 2) (hA : f x₀ ≤ A) (hB : f x₁ ≤ B) {x : ℝ} (hx : x ∈ Icc x₀ x₁) : f x ≤ ceiling K x₀ x₁ A B := by
  have h01 := hx.1.trans hx.2
  rcases h01.eq_or_lt with e | hlt
  · have : x = x₀ := le_antisymm (e ▸ hx.2) hx.1
    subst this; subst e
    refine hA.trans ?_
    unfold ceiling; simp
  have w : 0 < x₁ - x₀ := sub_pos.2 hlt
  have l0 : 0 ≤ (x - x₀) / (x₁ - x₀) := div_nonneg (sub_nonneg.2 hx.1) w.le
  have l1 : (x - x₀) / (x₁ - x₀) ≤ 1 := by rw [div_le_one w]; linarith [hx.2]
  have key := below_chord_convex (S := Unit) (L := fun x _ => f x) (P := f) (K := K) ⟨fun _ _ _ => le_rfl, fun _ _ => ⟨(), rfl⟩⟩ (fun _ _ => h) l0 l1 h01
  rw [div_mul_cancel₀ _ w.ne', add_sub_cancel, mul_assoc (1 / 2) K] at key
  obtain ⟨p, q⟩ := parabola A B (c := K * (x₁ - x₀) ^ 2) (by positivity) l0 l1
  have mono := add_le_add (mul_le_mul_of_nonneg_left hA (sub_nonneg.2 l1)) (mul_le_mul_of_nonneg_left hB l0)
  unfold ceiling
  split_ifs with hs
  · exact (key.trans (by linarith)).trans (p hs)
  · exact (key.trans (by linarith)).trans (q (not_le.1 hs))

/-- What the code has for a range of `θ`: a number that no best `pi` in it is above, one at each end that the log-likelihood does not pass, and a `K` that is no less than the page's. -/
structure ThetaRange (rows : List Row) where
  θ₀ : ℝ
  θ₁ : ℝ
  hi : ℝ
  A : ℝ
  B : ℝ
  K : ℝ
  low : 0 ≤ θ₀
  hi_lt : hi < 1
  best : ∀ θ, 0 < θ → θ₀ ≤ θ → θ ≤ θ₁ → ∀ pi, BestPi rows θ pi → pi ≤ hi
  hA : ∀ pi ∈ Ioo (0:ℝ) 1, logLik rows (betaGeo pi θ₀) ≤ A
  hB : ∀ pi ∈ Ioo (0:ℝ) 1, logLik rows (betaGeo pi θ₁) ≤ B
  hK : 0 ≤ K ∧ bendTheta rows hi θ₀ θ₁ ≤ K

/-- The same for a range of `φ = 1 / θ`, with a number that no best `pi` is below. -/
structure PhiRange (rows : List Row) where
  φ₀ : ℝ
  φ₁ : ℝ
  lo : ℝ
  A : ℝ
  B : ℝ
  K : ℝ
  low : 0 < φ₀
  best : ∀ φ, φ₀ ≤ φ → φ ≤ φ₁ → ∀ pi, BestPi rows (1 / φ) pi → lo ≤ pi
  hA : ∀ pi ∈ Ioo (0:ℝ) 1, logLik rows (betaGeo pi (1 / φ₀)) ≤ A
  hB : ∀ pi ∈ Ioo (0:ℝ) 1, logLik rows (betaGeo pi (1 / φ₁)) ≤ B
  hK : 0 ≤ K ∧ bendPhi rows lo φ₀ φ₁ ≤ K

/-- **Theorem 15b** of counts.rst, (i): the ceiling on a range of `θ`. -/
theorem betaGeo_theta_ceiling (hr : Late rows) (R : ThetaRange rows) {θ pi : ℝ} (h : 0 < θ) (hθ : θ ∈ Icc R.θ₀ R.θ₁) (hpi : BestPi rows θ pi) : logLik rows (betaGeo pi θ) ≤ ceiling R.K R.θ₀ R.θ₁ R.A R.B := by
  have C := chart_theta (θ₁ := R.θ₁) hpi.1.1 (R.best θ h hθ.1 hθ.2 pi hpi) R.hi_lt R.low
  have k := more_bend (betaGeo_rows_bend C rows hr.legal) R.hK.2
  have e : ∀ x ∈ Icc R.θ₀ R.θ₁, logLik rows (betaGeo pi x) = (rows.map fun r => r.n * log (known (passes pi x) r)).sum := fun x hx => logLik_known hr (R.low.trans hx.1) hpi.1
  have h01 := hθ.1.trans hθ.2
  refine under_ceiling (f := fun x => logLik rows (betaGeo pi x)) R.hK.1 (k.congr fun x hx => ?_) (R.hA pi hpi.1) (R.hB pi hpi.1) hθ
  simp only; rw [e x hx]

/-- **Theorem 15b** of counts.rst, (ii): the ceiling on a range of `φ`. -/
theorem betaGeo_phi_ceiling (hr : Late rows) (R : PhiRange rows) {φ pi : ℝ} (hφ : φ ∈ Icc R.φ₀ R.φ₁) (hpi : BestPi rows (1 / φ) pi) : logLik rows (betaGeo pi (1 / φ)) ≤ ceiling R.K R.φ₀ R.φ₁ R.A R.B := by
  have C := chart_phi (φ₁ := R.φ₁) hpi.1.1 (R.best φ hφ.1 hφ.2 pi hpi) hpi.1.2 R.low
  have k := more_bend (betaGeo_rows_bend C rows hr.legal) R.hK.2
  have e : ∀ x ∈ Icc R.φ₀ R.φ₁, logLik rows (betaGeo pi (1 / x)) = (rows.map fun r => r.n * log (known (passes pi (1 / x)) r)).sum := fun x hx => logLik_known hr (one_div_pos.2 (R.low.trans_le hx.1)).le hpi.1
  refine under_ceiling (f := fun x => logLik rows (betaGeo pi (1 / x))) R.hK.1 (k.congr fun x hx => ?_) (R.hA pi hpi.1) (R.hB pi hpi.1) hφ
  simp only; rw [e x hx]

/-! ## Next to `φ = 0` -/

/-- `∑ 1 / j` from `a` to `b`. -/
noncomputable def harm (a b : ℕ) : ℝ := ∑ j ∈ Finset.Icc a b, 1 / (j:ℝ)

/-- What the page has for the log of the chance of a row next to `φ = 0`, with `w` the chance to pass the first trial. -/
noncomputable def rowTop (φ w : ℝ) (r : Row) : ℝ :=
  min 0 (if r.b = ⊤ then (if r.e = 0 ∧ 1 ≤ r.s then log w else 0) else if 1 ≤ r.s then log (φ * harm r.s r.b.toNat) else log (1 - w + φ * harm 1 r.b.toNat))

/-- The page's bound of (iii). -/
noncomputable def nearTop (rows : List Row) (φ w : ℝ) : ℝ := (rows.map fun r => r.n * rowTop φ w r).sum

lemma harm_pos {a b : ℕ} (h1 : 1 ≤ a) (h : a ≤ b) : 0 < harm a b := Finset.sum_pos (fun j hj => one_div_pos.2 (Nat.cast_pos.2 (h1.trans (Finset.mem_Icc.1 hj).1))) (Finset.nonempty_Icc.2 h)
lemma harm_nonneg (a b : ℕ) : 0 ≤ harm a b := Finset.sum_nonneg fun j _ => by positivity

/-- One row, under any chances to pass that are near 1 from the second trial on. -/
lemma near_row {ρ : ℕ → ℝ} {φ : ℝ} (h0 : ∀ j, 0 < ρ j) (h1 : ∀ j, ρ j ≤ 1) (h : ∀ j, 1 ≤ j → 1 - ρ j ≤ φ * (1 / j)) {r : Row} (hr : r.Legal) (hk : 0 < known ρ r) : log (known ρ r) ≤ rowTop φ (ρ 0) r := by
  have prod1 : ∀ A : Finset ℕ, ∏ j ∈ A, ρ j ≤ 1 := fun A => Finset.prod_le_one₀ (fun j _ => (h0 j).le) fun j _ => h1 j
  have prod0 : ∀ A : Finset ℕ, 0 < ∏ j ∈ A, ρ j := fun A => Finset.prod_pos fun j _ => h0 j
  have one : known ρ r ≤ 1 := by
    unfold known
    split_ifs
    · rw [mul_one]; exact prod1 _
    · exact mul_le_one₀ (prod1 _) (by linarith [prod1 (Finset.Icc r.s r.b.toNat)]) (by linarith [prod0 (Finset.Icc r.s r.b.toNat)])
  refine le_min (log_nonpos hk.le one) ?_
  split_ifs with hb he hs
  · refine log_le_log hk ?_
    rw [known, ite_eq_left hb, mul_one, Finset.prod_Ico_eq_prod_range, he.1] at *
    rw [show r.s - 0 = (r.s - 1) + 1 by have := he.2; omega, Finset.prod_range_succ']
    simp only [zero_add]
    exact mul_le_of_le_one_left (h0 0).le (Finset.prod_le_one₀ (fun j _ => (h0 _).le) fun j _ => h1 _)
  · exact log_nonpos hk.le one
  · refine log_le_log hk ?_
    rw [known_sum _ hr hb, harm, Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    exact (mul_le_of_le_one_left (by linarith [h1 i]) (prod1 _)).trans (h i (hs.trans (Finset.mem_Icc.1 hi).1))
  · refine log_le_log hk ?_
    have s0 : r.s = 0 := by omega
    rw [known_sum _ hr hb, harm, Finset.mul_sum, s0, icc_ico 0 _ (Nat.zero_le _)]
    rw [show 0 + (r.b.toNat + 1 - 0) = r.b.toNat + 1 by omega, Finset.sum_eq_sum_Ico_succ_bot (Nat.succ_pos _)]
    refine add_le_add ?_ ?_
    · exact mul_le_of_le_one_left (by linarith [h1 0]) (prod1 _)
    · have e : Finset.Ico (0 + 1) (r.b.toNat + 1) = Finset.Icc 1 r.b.toNat := by ext j; simp
      rw [e]
      refine Finset.sum_le_sum fun i hi => ?_
      exact (mul_le_of_le_one_left (by linarith [h1 i]) (prod1 _)).trans (h i (Finset.mem_Icc.1 hi).1)

lemma rowTop_mono {φ φ' w : ℝ} (h0 : 0 < φ) (h : φ ≤ φ') (hw : w < 1) {r : Row} (hr : r.Legal) : rowTop φ w r ≤ rowTop φ' w r := by
  refine min_le_min le_rfl ?_
  split_ifs with hb he hs
  · exact le_rfl
  · exact le_rfl
  · have p := harm_pos hs (row_order hr hb)
    exact log_le_log (by positivity) (mul_le_mul_of_nonneg_right h p.le)
  · have p := harm_nonneg 1 r.b.toNat
    exact log_le_log (by have := mul_nonneg h0.le p; linarith) (by linarith [mul_le_mul_of_nonneg_right h p])

lemma near_all {ρ : ℕ → ℝ} {φ φ' : ℝ} (hr : ∀ r ∈ rows, r.Legal) (hφ : 0 < φ) (hle : φ ≤ φ') (h0 : ∀ j, 0 < ρ j) (h1 : ∀ j, ρ j ≤ 1) (hw : ρ 0 < 1) (h : ∀ j, 1 ≤ j → 1 - ρ j ≤ φ * (1 / j)) (hk : ∀ r ∈ rows, 0 < known ρ r) :
    (rows.map fun r => r.n * log (known ρ r)).sum ≤ nearTop rows φ' (ρ 0) :=
  List.sum_le_sum fun r m => mul_le_mul_of_nonneg_left ((near_row h0 h1 h (hr r m) (hk r m)).trans (rowTop_mono hφ hle hw (hr r m))) (hr r m).weight.le

/-- What the code works out where some row starts late and ends: only those rows, at one `φ`. -/
theorem betaGeo_near_late (hr : ∀ r ∈ rows, r.Legal) {φ w : ℝ} : nearTop rows φ w ≤ (rows.map fun r => if r.b ≠ ⊤ ∧ 1 ≤ r.s then r.n * log (φ * harm r.s r.b.toNat) else 0).sum := by
  refine List.sum_le_sum fun r m => ?_
  have n := (hr r m).weight
  split_ifs with h
  · refine mul_le_mul_of_nonneg_left ((min_le_right _ _).trans (le_of_eq ?_)) n.le
    rw [ite_eq_right h.1, ite_eq_left h.2]
  · exact mul_nonpos_of_nonneg_of_nonpos n.le (min_le_left _ _)

/-- The weight of the units from the start that passed their first trial and are still running, and of those that failed. -/
noncomputable def ranOn (rows : List Row) : ℝ := (rows.map fun r => r.n * if r.b = ⊤ ∧ r.e = 0 ∧ 1 ≤ r.s then 1 else 0).sum

/-- The best `w` that the code uses. -/
noncomputable def bestW (rows : List Row) (φ h : ℝ) : ℝ := min 1 ((1 + φ * h) * ranOn rows / (goneWeight rows + ranOn rows))

/-- What the code works out where no row starts late and ends: with `h` no less than any `∑ 1 / j`, the highest value over `w` has a formula. -/
theorem betaGeo_near_early (hr : ∀ r ∈ rows, r.Legal) (hn : ∀ r ∈ rows, r.b ≠ ⊤ → r.s = 0) (hf : ∃ r ∈ rows, r.b ≠ ⊤) (hp : ∃ r ∈ rows, r.e = 0 ∧ 1 ≤ r.s) {φ h w : ℝ} (hφ : 0 < φ) (hh : 0 ≤ h) (hw : ∀ r ∈ rows, r.b ≠ ⊤ → harm 1 r.b.toNat ≤ h) (w0 : 0 < w) (w1 : w < 1) :
    nearTop rows φ w ≤ ranOn rows * log (bestW rows φ h) + goneWeight rows * log (1 + φ * h - bestW rows φ h) := by
  have step : nearTop rows φ w ≤ ranOn rows * log w + goneWeight rows * log (1 + φ * h - w) := by
    unfold nearTop ranOn goneWeight
    have gen : ∀ k : List Row, (∀ r ∈ k, r ∈ rows) → (k.map fun r => r.n * rowTop φ w r).sum ≤ (k.map fun r => r.n * if r.b = ⊤ ∧ r.e = 0 ∧ 1 ≤ r.s then (1:ℝ) else 0).sum * log w + (k.map fun r => r.n * gone r).sum * log (1 + φ * h - w) := by
      intro k
      induction k with
      | nil => intro _; simp
      | cons r k ih =>
        intro hk
        have a := ih fun q hq => hk q (by simp [hq])
        have m := hk r (by simp)
        have n := (hr r m).weight
        have b : rowTop φ w r ≤ (if r.b = ⊤ ∧ r.e = 0 ∧ 1 ≤ r.s then (1:ℝ) else 0) * log w + gone r * log (1 + φ * h - w) := by
          unfold rowTop gone
          by_cases hb : r.b = ⊤
          · by_cases he : r.e = 0 ∧ 1 ≤ r.s
            · simp [hb, he]
            · simp [hb, he]
          · have s0 := hn r m hb
            simp only [hb, s0, false_and, ite_false]
            rw [ite_eq_right (by omega : ¬(1 ≤ 0)), zero_mul, zero_add, one_mul]
            refine (min_le_right _ _).trans (log_le_log ?_ ?_)
            · have := mul_nonneg hφ.le (harm_nonneg 1 r.b.toNat); linarith
            · linarith [mul_le_mul_of_nonneg_left (hw r m hb) hφ.le]
        have b' := mul_le_mul_of_nonneg_left b n.le
        simp only [List.map_cons, List.sum_cons]
        linarith
    exact gen rows fun _ h => h
  refine step.trans ?_
  -- the highest point over `w`
  have pos : ∀ f : Row → ℝ, (∀ r ∈ rows, 0 ≤ r.n * f r) → (∃ r ∈ rows, 0 < r.n * f r) → 0 < (rows.map fun r => r.n * f r).sum := fun f h1 h2 => by
    have := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun r => r.n * f r) h1 h2
    simpa using this
  have e0 : 0 < goneWeight rows := by
    refine pos gone (fun r m => mul_nonneg (hr r m).weight.le (by unfold gone; split_ifs <;> norm_num)) ?_
    obtain ⟨r, m, hb⟩ := hf
    exact ⟨r, m, by rw [gone, ite_eq_right hb, mul_one]; exact (hr r m).weight⟩
  have a0 : 0 < ranOn rows := by
    refine pos (fun r => if r.b = ⊤ ∧ r.e = 0 ∧ 1 ≤ r.s then 1 else 0) (fun r m => mul_nonneg (hr r m).weight.le (by split_ifs <;> norm_num)) ?_
    obtain ⟨r, m, he, hs⟩ := hp
    have hb : r.b = ⊤ := by by_contra hb; have := hn r m hb; omega
    exact ⟨r, m, by simp only [hb, he, hs, and_self, ite_true, mul_one]; exact (hr r m).weight⟩
  set a := ranOn rows
  set e := goneWeight rows
  set W := 1 + φ * h with hW
  have W1 : 1 ≤ W := by have := mul_nonneg hφ.le hh; linarith
  have cut : ∀ v, 0 < v → 0 < W - v → (w - v) * (a / v - e / (W - v)) ≤ 0 → a * log w + e * log (W - w) ≤ a * log v + e * log (W - v) := fun v v0 v1 k => by
    have x := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos w0 v0)) a0.le
    have y := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos (show 0 < W - w by linarith) v1)) e0.le
    rw [log_div w0.ne' v0.ne'] at x
    rw [log_div (by linarith) v1.ne'] at y
    have : a * (w / v - 1) + e * ((W - w) / (W - v) - 1) = (w - v) * (a / v - e / (W - v)) := by have := v0.ne'; have := v1.ne'; field_simp; ring
    linarith
  unfold bestW
  rcases le_total 1 (W * a / (e + a)) with c | c
  · rw [min_eq_left c]
    rw [le_div_iff₀ (by positivity)] at c
    have W2 : 0 < W - 1 := by nlinarith
    refine cut 1 one_pos W2 (mul_nonpos_of_nonpos_of_nonneg (by linarith) ?_)
    rw [div_one, sub_nonneg, div_le_iff₀ W2]; linarith
  · rw [min_eq_right c]
    have s : 0 < e + a := by positivity
    have v1 : W - W * a / (e + a) = W * e / (e + a) := by field_simp; ring
    refine cut _ (by positivity) (by rw [v1]; positivity) (le_of_eq ?_)
    rw [v1]
    have : a / (W * a / (e + a)) - e / (W * e / (e + a)) = 0 := by have := W1.trans_lt' one_pos; field_simp; ring
    rw [this, mul_zero]

/-! ## The theorem -/

lemma log_allKnown {ρ : ℕ → ℝ} (hk : ∀ r ∈ rows, 0 < known ρ r) : 0 < allKnown rows ρ ∧ log (allKnown rows ρ) = (rows.map fun r => r.n * log (known ρ r)).sum := by
  unfold allKnown
  induction rows with
  | nil => simp
  | cons r k ih =>
    obtain ⟨a, b⟩ := ih fun q hq => hk q (by simp [hq])
    have p := rpow_pos_of_pos (hk r (by simp)) r.n
    simp only [List.map_cons, List.prod_cons, List.sum_cons]
    exact ⟨mul_pos p a, by rw [log_mul p.ne' a.ne', b, log_rpow (hk r (by simp))]⟩

/-- **Theorem 15b** of counts.rst. Let some row end, and let some unit seen from the start be known to have passed its first trial. Let a BetaGeometric have the log-likelihood `l₀` or more, which no Geometric passes, and let the bound of (iii) be at most `l₀` at some `φ* ≤ 1`, whatever `w` is. Let ranges of `θ` cover all from 0 to 1, and
ranges of `φ = 1 / θ` all from `φ*` to 1, and let the ceiling of Theorem 15 be at most `l₀ + δ` on each. Then there is a best BetaGeometric, and none is above `l₀ + δ`. -/
theorem betaGeo_ceiling (hr : Late rows) (he : ∃ r ∈ rows, r.Ends) (hp : ∃ r ∈ rows, r.StartsLate ∧ r.e = 0) {l₀ δ φs : ℝ} (hδ : 0 ≤ δ) {x : ℝ × ℝ} (hx : x ∈ BetaSet) (hl : l₀ ≤ logLik rows (betaGeo x.1 x.2))
    (hg : ∀ p ∈ Ioo (0:ℝ) 1, logLik rows (geometric p) ≤ l₀) (h0 : 0 < φs) (near : ∀ w ∈ Ioo (0:ℝ) 1, nearTop rows φs w ≤ l₀)
    {A : List (ThetaRange rows)} {B : List (PhiRange rows)} (coverA : ∀ θ, 0 ≤ θ → θ ≤ 1 → ∃ R ∈ A, θ ∈ Icc R.θ₀ R.θ₁) (coverB : ∀ φ, φs ≤ φ → φ ≤ 1 → ∃ R ∈ B, φ ∈ Icc R.φ₀ R.φ₁)
    (hA : ∀ R ∈ A, ceiling R.K R.θ₀ R.θ₁ R.A R.B ≤ l₀ + δ) (hB : ∀ R ∈ B, ceiling R.K R.φ₀ R.φ₁ R.A R.B ≤ l₀ + δ) :
    (∃ x, Highest (fun x : ℝ × ℝ => lik rows (betaGeo x.1 x.2)) BetaSet x) ∧ ∀ x ∈ BetaSet, logLik rows (betaGeo x.1 x.2) ≤ l₀ + δ := by
  have law := betaGeo_law hx.1 hx.2.1 hx.2.2
  have px := law.lik_pos hr.legal
  have lx : l₀ ≤ log (lik rows (betaGeo x.1 x.2)) := by rw [law.log_lik hr.legal]; exact hl
  constructor
  · refine (betaGeo_best_iff hr he hp).2 ⟨x, hx, fun p hp' => ?_, fun hno w hw => ?_⟩
    · -- a Geometric is `θ = 0`
      have e : geometric p = betaGeo p 0 := by rw [geometric_trials, betaGeo_trials]; congr 1; ext j; simp [passes]
      have kp : ∀ r ∈ rows, 0 < known (passes p 0) r := fun r m => known_pos (fun j => passes_pos hp'.2 le_rfl j) (fun j => passes_lt_one hp'.1 le_rfl j) (hr.legal r m)
      obtain ⟨a, b⟩ := log_allKnown kp
      have l : lik rows (geometric p) = allKnown rows (passes p 0) := by rw [e, betaGeo_trials, lik_byTrials hr fun r _ => (Finset.prod_pos fun j _ => passes_pos hp'.2 le_rfl j).ne']
      have g := hg p hp'
      rw [e, logLik_known hr le_rfl hp'] at g
      rw [l]
      exact (log_le_log_iff a px).1 ((b.trans_le g).trans lx)
    · -- failing on the first trial or never
      set ρ : ℕ → ℝ := fun j => if j = 0 then w else 1 with hρ
      have r0 : ∀ j, 0 < ρ j := fun j => by simp only [hρ]; split_ifs <;> [exact hw.1; exact one_pos]
      have r1 : ∀ j, ρ j ≤ 1 := fun j => by simp only [hρ]; split_ifs <;> [exact hw.2.le; exact le_rfl]
      have kp : ∀ r ∈ rows, 0 < known ρ r := fun r m => by
        by_cases hb : r.b = ⊤
        · rw [known, ite_eq_left hb, mul_one]; exact Finset.prod_pos fun j _ => r0 j
        · have hs : r.s = 0 := by
            have := hno r m (lt_top_iff_ne_top.2 hb)
            unfold Row.StartsLate at this; omega
          rw [known_sum _ (hr.legal r m) hb]
          refine (mul_pos (Finset.prod_pos fun j _ => r0 j) ?_).trans_le (Finset.single_le_sum (f := fun i => (∏ j ∈ Finset.Ico r.e i, ρ j) * (1 - ρ i)) (fun i _ => mul_nonneg (Finset.prod_pos fun j _ => r0 j).le (by linarith [r1 i])) (Finset.mem_Icc.2 ⟨hs.le, Nat.zero_le _⟩ : 0 ∈ Finset.Icc r.s r.b.toNat))
          simp [hρ, hw.2]
      obtain ⟨a, b⟩ := log_allKnown kp
      have l : lik rows (neverOr w) = allKnown rows ρ := by rw [neverOr_trials, lik_byTrials hr fun r _ => (Finset.prod_pos fun j _ => r0 j).ne']
      have k := near_all hr.legal h0 le_rfl r0 r1 (by simp [hρ, hw.2]) (fun j hj => by simp only [hρ]; rw [ite_eq_right (by omega), sub_self]; positivity) kp
      have k' := near (ρ 0) (by simpa [hρ] using hw)
      rw [l]
      exact (log_le_log_iff a px).1 ((b.trans_le (k.trans k')).trans lx)
  · intro y hy
    obtain ⟨pi, hpi, b1, -⟩ := betaGeo_one_best_at_theta hr he hp hy.2.2
    have lw := fun {q : ℝ} (h : q ∈ Ioo (0:ℝ) 1) => betaGeo_law h.1 h.2 hy.2.2
    have best : BestPi rows y.2 pi := ⟨hpi, fun q hq hne => by
      rw [← (lw hq).log_lik hr.legal, ← (lw hpi).log_lik hr.legal]
      exact log_lt_log ((lw hq).lik_pos hr.legal) (b1 q hq hne)⟩
    have step : logLik rows (betaGeo y.1 y.2) ≤ logLik rows (betaGeo pi y.2) := by
      rcases eq_or_ne y.1 pi with e | e
      · rw [e]
      · exact (best.2 y.1 ⟨hy.1, hy.2.1⟩ e).le
    refine step.trans ?_
    rcases le_total y.2 1 with c | c
    · obtain ⟨R, m, hR⟩ := coverA y.2 hy.2.2.le c
      exact (betaGeo_theta_ceiling hr R hy.2.2 hR best).trans (hA R m)
    · have f0 : 0 < 1 / y.2 := one_div_pos.2 hy.2.2
      have e : 1 / (1 / y.2) = y.2 := one_div_one_div _
      rcases le_total φs (1 / y.2) with d | d
      · obtain ⟨R, m, hR⟩ := coverB (1 / y.2) d (by rw [div_le_one hy.2.2]; exact c)
        have := betaGeo_phi_ceiling hr R hR (pi := pi) (by rw [e]; exact best)
        rw [e] at this
        exact this.trans (hB R m)
      · -- next to `φ = 0`
        rw [logLik_known hr hy.2.2.le hpi]
        have p0 : passes pi y.2 0 = 1 - pi := by simp [passes]
        have k := near_all (ρ := passes pi y.2) hr.legal f0 d (fun j => passes_pos hpi.2 hy.2.2.le j) (fun j => (passes_lt_one hpi.1 hy.2.2.le j).le) (passes_lt_one hpi.1 hy.2.2.le 0) (fun j hj => ?_)
          fun r m => known_pos (fun j => passes_pos hpi.2 hy.2.2.le j) (fun j => passes_lt_one hpi.1 hy.2.2.le j) (hr.legal r m)
        · have k' := near (passes pi y.2 0) (by rw [p0]; exact ⟨by linarith [hpi.2], by linarith [hpi.1]⟩)
          exact (k.trans k').trans (by linarith)
        · rw [one_sub_passes hy.2.2.le]
          have j0 : (0:ℝ) < j := Nat.cast_pos.2 hj
          have y0 := hy.2.2
          rw [div_mul_div_comm, one_mul, div_le_div_iff₀ (by positivity) (by positivity)]
          nlinarith [mul_pos y0 j0, hpi.2, mul_lt_mul_of_pos_right hpi.2 (mul_pos y0 j0)]

end Surpyval.CountsCeilingBetaBest

#print axioms Surpyval.CountsCeilingBetaBest.betaGeo_best_below
#print axioms Surpyval.CountsCeilingBetaBest.betaGeo_best_above
#print axioms Surpyval.CountsCeilingBetaBest.betaGeo_near_late
#print axioms Surpyval.CountsCeilingBetaBest.betaGeo_near_early
#print axioms Surpyval.CountsCeilingBetaBest.betaGeo_ceiling
