import SurpyvalProofs.MultistateTwoWay

/-!
# Constant hazards, some moves known only to lie between two times

Theorem 17 of `docs/proofs/multistate.rst`, parts (a), (b) and (d). `S` are the states and `H` the ways (moves) between them, from `src h`
to `dst h`, with the rates `q h ≥ 0`. Of each unit all moves are seen, in their order: the `j`-th in `(a j, a j + w j]`, or at `a j` where
`w j = 0`; it is seen from the time `b` to `e`. `chance` is the integral, over the times that are not known, of the product of
the rates of the moves and of `e^{-Λ}` to the power of the time in each state, `Λ` the state's total rate.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory
open Surpyval.MultistateWindows

namespace Surpyval.MultistateIntervals

variable {S H ρ : Type*} [Fintype S] [DecidableEq S] [Fintype H] [DecidableEq H] [Fintype ρ]

/-- The history of a unit: `m` moves, through the states `st`. -/
structure Hist (S H : Type*) where
  m : ℕ
  st : Fin (m + 1) → S
  way : Fin m → H
  b : ℝ
  e : ℝ
  a : Fin m → ℝ
  w : Fin m → ℝ
  n : ℝ

/-- The times at which the states begin and end, where the `j`-th move is `v j` after the earliest that it can be. -/
noncomputable def Hist.times (u : Hist S H) (v : Fin u.m → ℝ) : Fin (u.m + 2) → ℝ :=
  Fin.cons u.b (Fin.snoc (fun j => u.a j + v j) u.e : Fin (u.m + 1) → ℝ)

/-- The ways join the states, and the windows are in order and do not overlap. -/
def Hist.Legal (u : Hist S H) (src dst : H → S) : Prop :=
  0 < u.n ∧ (∀ j, src (u.way j) = u.st j.castSucc ∧ dst (u.way j) = u.st j.succ) ∧ (∀ j, 0 ≤ u.w j) ∧
    ∀ i : Fin (u.m + 1), u.times u.w i.castSucc ≤ u.times 0 i.succ

/-- The total rate out of a state (0 for a final one). -/
noncomputable def leave (src : H → S) (q : H → ℝ) (r : S) : ℝ := ∑ h, if src h = r then q h else 0

/-- The unknown times as numbers for all moves. -/
noncomputable def Hist.fill (u : Hist S H) (v : {j // 0 < u.w j} → ℝ) (j : Fin u.m) : ℝ := if h : 0 < u.w j then v ⟨j, h⟩ else 0

/-- `∑ Λ ×` the time spent, over the states of the unit. -/
noncomputable def Hist.spent (u : Hist S H) (L : S → ℝ) (v : Fin u.m → ℝ) : ℝ :=
  ∑ i : Fin (u.m + 1), L (u.st i) * (u.times v i.succ - u.times v i.castSucc)

/-- The chance (or density) of what is seen of the unit. -/
noncomputable def Hist.chance (u : Hist S H) (src : H → S) (q : H → ℝ) : ℝ :=
  ∫ v in Set.pi univ fun j : {j // 0 < u.w j} => Ioc 0 (u.w j),
    (∏ j, q (u.way j)) * exp (-u.spent (leave src q) (u.fill v))

/-! ## (a) -/

lemma times_sub (u : Hist S H) (L : S → ℝ) (v : Fin u.m → ℝ) :
    u.spent L v = u.spent L 0 + ∑ j, (L (u.st j.castSucc) - L (u.st j.succ)) * v j := by
  have e : ∀ v : Fin u.m → ℝ, u.spent L v
      = (∑ j : Fin u.m, L (u.st j.castSucc) * (u.a j + v j) + L (u.st (Fin.last _)) * u.e)
        - (L (u.st 0) * u.b + ∑ j : Fin u.m, L (u.st j.succ) * (u.a j + v j)) := fun v => by
    unfold Hist.spent
    simp only [mul_sub, Finset.sum_sub_distrib]
    congr 1
    · rw [Fin.sum_univ_castSucc]
      congr 1
      · refine Finset.sum_congr rfl fun j _ => ?_
        simp [Hist.times]
      · simp [Hist.times]
    · rw [Fin.sum_univ_succ]
      congr 1
      refine Finset.sum_congr rfl fun j _ => ?_
      congr 1
      rw [← Fin.succ_castSucc]
      simp [Hist.times]
  rw [e, e]
  simp only [Pi.zero_apply, add_zero, mul_add, Finset.sum_add_distrib, sub_mul, Finset.sum_sub_distrib]
  ring

lemma sum_fill (u : Hist S H) (f : Fin u.m → ℝ) (v : {j // 0 < u.w j} → ℝ) :
    ∑ j, f j * u.fill v j = ∑ j : {j // 0 < u.w j}, f j * v j := by
  rw [← Fintype.sum_subtype_add_sum_subtype (fun j => 0 < u.w j) fun j => f j * u.fill v j]
  have h1 : ∑ j : {j // ¬ 0 < u.w j}, f j * u.fill v j = 0 := Finset.sum_eq_zero fun j _ => by
    simp [Hist.fill, j.2]
  rw [h1, add_zero]
  exact Finset.sum_congr rfl fun j _ => by simp [Hist.fill, j.2]

/-- The integral over the unknown times is a product of integrals over one time each. -/
lemma chance_eq (u : Hist S H) (src : H → S) (q : H → ℝ) :
    u.chance src q = (∏ j, q (u.way j)) * (exp (-u.spent (leave src q) 0)
      * ∏ j : {j // 0 < u.w j}, total (u.w j) (leave src q (u.st j.1.castSucc) - leave src q (u.st j.1.succ))) := by
  set L := leave src q
  have e1 : ∀ v : {j // 0 < u.w j} → ℝ, exp (-u.spent L (u.fill v))
      = exp (-u.spent L 0) * ∏ j : {j // 0 < u.w j}, exp (-((L (u.st j.1.castSucc) - L (u.st j.1.succ)) * v j)) := fun v => by
    rw [times_sub, neg_add, exp_add, ← exp_sum, Finset.sum_neg_distrib, sum_fill]
  have e2 : ∫ v in Set.pi univ fun j : {j // 0 < u.w j} => Ioc 0 (u.w j),
      ∏ j : {j // 0 < u.w j}, exp (-((L (u.st j.1.castSucc) - L (u.st j.1.succ)) * v j))
      = ∏ j : {j // 0 < u.w j}, total (u.w j) (L (u.st j.1.castSucc) - L (u.st j.1.succ)) := by
    rw [volume_pi, Measure.restrict_pi_pi,
      integral_fintype_prod_eq_prod fun (j : {j // 0 < u.w j}) (x : ℝ) =>
        exp (-((L (u.st j.1.castSucc) - L (u.st j.1.succ)) * x))]
    refine Finset.prod_congr rfl fun j _ => ?_
    rw [total, intervalIntegral.integral_of_le j.2.le]
  have e3 : ∀ v : {j // 0 < u.w j} → ℝ, (∏ j, q (u.way j)) * exp (-u.spent L (u.fill v))
      = ((∏ j, q (u.way j)) * exp (-u.spent L 0))
        * ∏ j : {j // 0 < u.w j}, exp (-((L (u.st j.1.castSucc) - L (u.st j.1.succ)) * v j)) := fun v => by
    rw [e1, mul_assoc]
  rw [Hist.chance, integral_congr_ae (Eventually.of_forall e3), integral_const_mul, e2, mul_assoc]

/-- `D_h`: the weight of the moves by the way `h`. -/
noncomputable def moved (u : ρ → Hist S H) (h : H) : ℝ := ∑ i, (u i).n * ∑ j, if (u i).way j = h then 1 else 0

/-- `D_r`: the weight of the moves out of the state `r`. -/
noncomputable def outOf (u : ρ → Hist S H) (src : H → S) (r : S) : ℝ := ∑ h, if src h = r then moved u h else 0

/-- `B_r`: the time spent in `r` where every unknown time is the earliest that it can be. -/
noncomputable def timeB (u : ρ → Hist S H) (r : S) : ℝ :=
  ∑ i, (u i).n * ∑ k, if (u i).st k = r then (u i).times 0 k.succ - (u i).times 0 k.castSucc else 0

/-- `T_r`: the least time that the units can together have spent in `r`. -/
noncomputable def least (u : ρ → Hist S H) (r : S) : ℝ :=
  ∑ i, (u i).n * ∑ k, if (u i).st k = r then (u i).times 0 k.succ - (u i).times (u i).w k.castSucc else 0

/-- What the intervals add. -/
noncomputable def windows (u : ρ → Hist S H) (L : S → ℝ) : ℝ :=
  ∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j}, logTotal ((u i).w j) (L ((u i).st j.1.castSucc) - L ((u i).st j.1.succ))

/-- The part of the log-likelihood that depends on the total rates alone. -/
noncomputable def ofTotals (u : ρ → Hist S H) (src : H → S) (L : S → ℝ) : ℝ :=
  ∑ r, (outOf u src r * log (L r) - timeB u r * L r) + windows u L

/-- The log-likelihood. -/
noncomputable def logLik (u : ρ → Hist S H) (src : H → S) (q : H → ℝ) : ℝ := ∑ i, (u i).n * log ((u i).chance src q)

lemma le_leave {src : H → S} {q : H → ℝ} (hq : ∀ h, 0 ≤ q h) (h : H) : q h ≤ leave src q (src h) := by
  have := Finset.single_le_sum (f := fun k => if src k = src h then q k else 0)
    (fun k _ => by split_ifs; exacts [hq k, le_rfl]) (Finset.mem_univ h)
  simpa [leave] using this

lemma leave_nonneg {src : H → S} {q : H → ℝ} (hq : ∀ h, 0 ≤ q h) (r : S) : 0 ≤ leave src q r :=
  Finset.sum_nonneg fun k _ => by split_ifs; exacts [hq k, le_rfl]

/-- A sum over what is in a state, over the states. -/
lemma sum_by {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ] (f : ι → κ) (a : ι → ℝ) (L : κ → ℝ) :
    ∑ r, (∑ k, if f k = r then a k else 0) * L r = ∑ k, a k * L (f k) := by
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ => by simp [ite_mul]

lemma spent_total (u : ρ → Hist S H) (L : S → ℝ) : ∑ i, (u i).n * (u i).spent L 0 = ∑ r, timeB u r * L r := by
  have h : ∀ i, (u i).spent L 0
      = ∑ r, (∑ k, if (u i).st k = r then (u i).times 0 k.succ - (u i).times 0 k.castSucc else 0) * L r := fun i => by
    rw [sum_by, Hist.spent]; exact Finset.sum_congr rfl fun k _ => by ring
  simp_rw [h, timeB, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun i _ => by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun k _ => by ring

/-- **Theorem 17 (a)** of multistate.rst. Where every move that was seen has a rate above 0, `ℓ` is `∑ D_h log π_h`, `π_h` the share of the way `h`
among the rates out of its state, and a function of the total rates: `∑ (D_r log Λ_r - B_r Λ_r)`, and `K_w(Λ_r - Λ_s)` for each interval of
a move from `r` to `s`. -/
theorem intervals_split (u : ρ → Hist S H) (src : H → S) {q : H → ℝ}
    (hq : ∀ h, 0 ≤ q h) (hpos : ∀ i j, 0 < q ((u i).way j)) :
    logLik u src q = ∑ h, moved u h * log (q h / leave src q (src h)) + ofTotals u src (leave src q) := by
  set L := leave src q
  have hL : ∀ i j, 0 < L (src ((u i).way j)) := fun i j => lt_of_lt_of_le (hpos i j) (le_leave hq _)
  have h1 : ∀ i, log ((u i).chance src q) = ∑ j, (log (q ((u i).way j) / L (src ((u i).way j))) + log (L (src ((u i).way j))))
      - (u i).spent L 0 + ∑ j : {j // 0 < (u i).w j}, logTotal ((u i).w j) (L ((u i).st j.1.castSucc) - L ((u i).st j.1.succ)) :=
    fun i => by
      have a1 : (∏ j, q ((u i).way j)) ≠ 0 := (Finset.prod_pos fun j _ => hpos i j).ne'
      have a2 : ∏ j : {j // 0 < (u i).w j}, total ((u i).w j) (L ((u i).st j.1.castSucc) - L ((u i).st j.1.succ)) ≠ 0 :=
        (Finset.prod_pos fun j _ => total_pos j.2 _).ne'
      rw [chance_eq, log_mul a1 (mul_ne_zero (exp_pos _).ne' a2), log_mul (exp_pos _).ne' a2, log_exp,
        log_prod fun j _ => (hpos i j).ne', log_prod fun j _ => (total_pos j.2 _).ne']
      have a3 : ∀ j, log (q ((u i).way j) / L (src ((u i).way j))) + log (L (src ((u i).way j))) = log (q ((u i).way j)) :=
        fun j => by rw [log_div (hpos i j).ne' (hL i j).ne']; ring
      rw [Finset.sum_congr rfl fun j _ => a3 j]
      simp only [logTotal]; ring
  have byWay : ∀ f : H → ℝ, ∑ i, (u i).n * ∑ j, f ((u i).way j) = ∑ h, moved u h * f h := fun f => by
    have : ∀ i, ∑ j, f ((u i).way j) = ∑ h, (∑ j, if (u i).way j = h then (1 : ℝ) else 0) * f h := fun i => by
      rw [sum_by]; simp
    simp_rw [this, moved, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun h _ => Finset.sum_congr rfl fun i _ => by
      rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun j _ => by ring
  have byState : ∑ r, outOf u src r * log (L r) = ∑ h, moved u h * log (L (src h)) := sum_by src (moved u) fun r => log (L r)
  rw [logLik, ofTotals, windows, Finset.sum_sub_distrib, byState, ← spent_total, ← byWay fun h => log (q h / L (src h)),
    ← byWay fun h => log (L (src h)), ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [h1, Finset.sum_add_distrib]; ring

/-! ## (d) -/

/-- What the windows and the times give is at most what it would be with the least time in every state. -/
lemma window_le {u : Hist S H} {src dst : H → S} (hu : u.Legal src dst) {L : S → ℝ} (hL : ∀ r, 0 ≤ L r) :
    -u.spent L 0 + ∑ j : {j // 0 < u.w j}, logTotal (u.w j) (L (u.st j.1.castSucc) - L (u.st j.1.succ))
      ≤ -(∑ k, L (u.st k) * (u.times 0 k.succ - u.times u.w k.castSucc)) + ∑ j : {j // 0 < u.w j}, log (u.w j) := by
  -- each time at the end of its window at which the least is spent
  set c : Fin u.m → ℝ := fun j => L (u.st j.castSucc) - L (u.st j.succ)
  set v : Fin u.m → ℝ := fun j => if 0 ≤ c j then 0 else u.w j
  have hv : ∀ j, 0 ≤ v j ∧ v j ≤ u.w j := fun j => by
    simp only [v]; split_ifs
    · exact ⟨le_rfl, hu.2.2.1 j⟩
    · exact ⟨hu.2.2.1 j, le_rfl⟩
  have h1 : ∀ j : {j // 0 < u.w j}, logTotal (u.w j) (c j) ≤ log (u.w j) - c j * v j := fun j => by
    have hw := j.2
    have key : total (u.w j) (c j) ≤ u.w j * exp (-(c j * v j)) := by
      have : total (u.w j) (c j) ≤ ∫ _ in (0 : ℝ)..u.w j, exp (-(c j * v j)) := by
        refine intervalIntegral.integral_mono_on hw.le (Continuous.intervalIntegrable (by fun_prop) _ _)
          (Continuous.intervalIntegrable (by fun_prop) _ _) fun x hx => exp_le_exp.mpr ?_
        simp only [v]; split_ifs with h
        · nlinarith [mul_nonneg h hx.1]
        · push Not at h; nlinarith [mul_nonneg_of_nonpos_of_nonpos h.le (by linarith [hx.2] : x - u.w j ≤ 0)]
      simpa using this
    have := log_le_log (total_pos hw _) key
    rwa [log_mul hw.ne' (exp_pos _).ne', log_exp, ← sub_eq_add_neg] at this
  have h2 : ∑ j, c j * v j = ∑ j : {j // 0 < u.w j}, c j * v j := by
    rw [← Fintype.sum_subtype_add_sum_subtype (fun j => 0 < u.w j) fun j => c j * v j]
    have : ∑ j : {j // ¬ 0 < u.w j}, c j * v j = 0 := Finset.sum_eq_zero fun j _ => by
      have h0 : u.w j = 0 := le_antisymm (not_lt.mp j.2) (hu.2.2.1 j)
      have := hv j
      rw [h0] at this
      rw [le_antisymm this.2 this.1, mul_zero]
    rw [this, add_zero]
  have h3 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => h1 j
  rw [Finset.sum_sub_distrib, ← h2] at h3
  have h4 := times_sub u L v
  -- the time in each state is at least the least
  have h5 : ∑ k, L (u.st k) * (u.times 0 k.succ - u.times u.w k.castSucc) ≤ u.spent L v := by
    refine Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (sub_le_sub ?_ ?_) (hL _)
    · simp only [Hist.times, Fin.cons_succ]
      refine Fin.lastCases ?_ (fun j => ?_) k
      · simp
      · simp [(hv j).1]
    · refine Fin.cases ?_ (fun j => ?_) k
      · simp [Hist.times]
      · rw [← Fin.succ_castSucc]; simp [Hist.times, (hv j).2]
  linarith

lemma spent_least (u : ρ → Hist S H) (L : S → ℝ) :
    ∑ i, (u i).n * ∑ k, L ((u i).st k) * ((u i).times 0 k.succ - (u i).times (u i).w k.castSucc) = ∑ r, least u r * L r := by
  have h : ∀ i, ∑ k, L ((u i).st k) * ((u i).times 0 k.succ - (u i).times (u i).w k.castSucc)
      = ∑ r, (∑ k, if (u i).st k = r then (u i).times 0 k.succ - (u i).times (u i).w k.castSucc else 0) * L r := fun i => by
    rw [sum_by]; exact Finset.sum_congr rfl fun k _ => by ring
  simp_rw [h, least, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun i _ => by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun k _ => by ring

/-- **Theorem 17 (d)** of multistate.rst, any box: with `M r` at least `D_r log Λ_r - T_r Λ_r` for the total rates `Λ_r ≥ 0` in question, the part
of `ℓ` that depends on the totals is at most `∑ M r` and the logs of the windows' widths. -/
theorem intervals_box_any {u : ρ → Hist S H} {src dst : H → S} (hu : ∀ i, (u i).Legal src dst) {L : S → ℝ} (hL : ∀ r, 0 ≤ L r)
    {M : S → ℝ} (hM : ∀ r, outOf u src r * log (L r) - least u r * L r ≤ M r) :
    ofTotals u src L ≤ ∑ r, M r + ∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j}, log ((u i).w j) := by
  have h1 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => mul_le_mul_of_nonneg_left (window_le (hu i) hL) (hu i).1.le
  simp only [mul_add, mul_neg, Finset.sum_add_distrib, Finset.sum_neg_distrib] at h1
  rw [spent_total, spent_least] at h1
  have h2 := Finset.sum_le_sum fun r (_ : r ∈ Finset.univ) => hM r
  rw [Finset.sum_sub_distrib] at h2
  unfold ofTotals windows
  rw [Finset.sum_sub_distrib]
  linarith

end Surpyval.MultistateIntervals

#print axioms Surpyval.MultistateIntervals.intervals_split
#print axioms Surpyval.MultistateIntervals.intervals_box_any
