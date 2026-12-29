import SurpyvalProofs.EquivalenceCover
import SurpyvalProofs.EquivalenceEnds

/-!
# Ageing since a service: enough for a best answer

`docs/proofs/equivalence_ageing.rst`, Theorem 7: any censoring, no late entry. On a bounded range of the number `b` of the rate the ages move continuously and stay above 0; far out the failures alone take the log-likelihood to minus infinity (Theorem 8).
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceEnough

open Surpyval.DirectSpacingsLaw Surpyval.EquivalenceCeiling Surpyval.EquivalenceModel Surpyval.EquivalenceCover Surpyval.EquivalenceGaps Surpyval.EquivalenceEnds Surpyval.EquivalenceSpread

variable {K : Law} {ι : Type*} [Fintype ι]

/-! ## The rows -/

/-- What is known of a unit, by its history, the list of its gaps. -/
inductive Seen where
  | failedAt (g : List ℝ)
  | running (g : List ℝ)
  | failedBy (g : List ℝ)
  | failedBetween (l r : List ℝ)

/-- `r` goes on from `l`: the same gaps, the last one longer or closed by a service and followed by others. -/
def GoesOn (l r : List ℝ) : Prop := ∃ (i : List ℝ) (s s' : ℝ) (e : List ℝ), l = i ++ [s] ∧ r = i ++ s' :: e ∧ s ≤ s' ∧ (s < s' ∨ e ≠ [])

/-- Gaps above 0, one at least; an interval goes on. -/
def Seen.Legal : Seen → Prop
  | .failedAt g | .running g | .failedBy g => g ≠ [] ∧ ∀ x ∈ g, 0 < x
  | .failedBetween l r => (∀ x ∈ l, 0 < x) ∧ (∀ x ∈ r, 0 < x) ∧ GoesOn l r

/-- The row of Theorem 11, by the logs of its effective ages as `b` moves. -/
noncomputable def Seen.row : Seen → EquivalenceCeiling.Row
  | .failedAt g => .failedAt fun b => log (effAge g b)
  | .running g => .running fun b => log (effAge g b)
  | .failedBy g => .failedBy fun b => log (effAge g b)
  | .failedBetween l r => .failedBetween (fun b => log (effAge l b)) fun b => log (effAge r b)

/-- What a failure's rate of ageing adds, `b s - log v(b)`. -/
noncomputable def Seen.rate (b : ℝ) : Seen → ℝ
  | .failedAt g => b * g.getLastD 0 - log (effAge g b)
  | _ => 0

/-- `T` is in the closed range of the unit's effective age at `b`. -/
def Seen.Suits (b T : ℝ) : Seen → Prop
  | .failedAt g => effAge g b = T
  | .running g => effAge g b ≤ T
  | .failedBy g => T ≤ effAge g b
  | .failedBetween l r => effAge l b ≤ T ∧ T ≤ effAge r b

/-- The log-likelihood at the life's place `a` and shape `be` and the number `b` of the rate `e^(b σ)`. -/
noncomputable def logLik (K : Law) (n : ι → ℝ) (u : ι → Seen) (a be b : ℝ) : ℝ :=
  ell K n (fun i => (u i).row) (fun _ (j : Fin 0) => j.elim0) (fun b => ∑ i, n i * (u i).rate b) a (fun j => j.elim0) be b

lemma logLik_eq (n : ι → ℝ) (u : ι → Seen) (a be b : ℝ) : logLik K n u a be b =
    ∑ i, n i * ((u i).row.exact * log be + (u i).row.term K (a + be * ((u i).row.logs b).1, a + be * ((u i).row.logs b).2)) + ∑ i, n i * (u i).rate b := by
  simp [logLik, ell, EquivalenceCeiling.Row.places]

lemma goes_on_lt {l r : List ℝ} (hl : ∀ x ∈ l, 0 < x) (hr : ∀ x ∈ r, 0 < x) (h : GoesOn l r) (b : ℝ) : 0 < effAge l b ∧ effAge l b < effAge r b := by
  obtain ⟨i, s, s', e, rfl, rfl, h1, h2⟩ := h
  refine ⟨effAge_pos (by simp) hl b, ?_⟩
  have s0 : 0 < s := hl s (by simp)
  have e1 : ∀ x (e : List ℝ), effAge (i ++ x :: e) b = effAge i b + (EquivalenceService.piece 0 x b + effAge e b) := fun x e => by simp [effAge]
  have mono : ∀ {x y : ℝ}, x ≤ y → EquivalenceService.piece 0 y b = EquivalenceService.piece 0 x b + EquivalenceService.piece x y b := fun {x y} _ =>
    (intervalIntegral.integral_add_adjacent_intervals (EquivalenceService.ii b _ _) (EquivalenceService.ii b _ _)).symm
  rw [e1, e1, mono h1]
  have hnil : effAge [] b = 0 := by simp [effAge]
  have hp : 0 ≤ EquivalenceService.piece s s' b := by
    rcases h1.eq_or_lt with h | h
    · rw [h]; simp [EquivalenceService.piece]
    · exact (EquivalenceService.piece_pos h b).le
  have he : 0 ≤ effAge e b := by
    rcases eq_or_ne e [] with h | h
    · rw [h, hnil]
    · exact (effAge_pos h (fun x hx => hr x (by simp [hx])) b).le
  rw [hnil]
  rcases h2 with h | h
  · have := EquivalenceService.piece_pos h b; linarith
  · have := effAge_pos h (fun x hx => hr x (by simp [hx])) b; linarith

lemma cont_log {g : List ℝ} (h : g ≠ [] ∧ ∀ x ∈ g, 0 < x) : Continuous fun b => log (effAge g b) :=
  (smooth_effAge g).continuous.log fun b => (effAge_pos h.1 h.2 b).ne'

lemma goes_on_ne {l r : List ℝ} (h : GoesOn l r) : l ≠ [] ∧ r ≠ [] := by
  obtain ⟨i, s, s', e, rfl, rfl, _⟩ := h; simp

lemma moves {n : ι → ℝ} {u : ι → Seen} (hu : ∀ i, (u i).Legal) (I : Set ℝ) : Moves (fun i => (u i).row) (fun b => ∑ i, n i * (u i).rate b) I where
  ages i := by
    have hi := hu i
    cases hr : u i <;> rw [hr] at hi <;> simp only [Seen.row, EquivalenceCeiling.Row.logs]
    · exact ((cont_log hi).prodMk (cont_log hi)).continuousOn
    · exact ((cont_log hi).prodMk (cont_log hi)).continuousOn
    · exact ((cont_log hi).prodMk (cont_log hi)).continuousOn
    · exact ((cont_log ⟨(goes_on_ne hi.2.2).1, hi.1⟩).prodMk (cont_log ⟨(goes_on_ne hi.2.2).2, hi.2.1⟩)).continuousOn
  known := by
    refine (continuous_finsetSum _ fun i _ => continuous_const.mul ?_).continuousOn
    have hi := hu i
    cases hr : u i <;> rw [hr] at hi <;> simp only [Seen.rate]
    · exact (continuous_id.mul continuous_const).sub (cont_log hi)
    all_goals exact continuous_const
  order b _ i := by
    have hi := hu i
    cases hr : u i <;> rw [hr] at hi <;> simp only [Seen.row, EquivalenceCeiling.Row.Legal]
    obtain ⟨h1, h2⟩ := goes_on_lt hi.1 hi.2.1 hi.2.2 b
    exact log_lt_log h1 h2

/-! ## On a bounded range of `b` -/

/-- A row that adds at least `c` has its places on the sides on which it does not allow them to go, by at most a number that grows as `|c|`. -/
lemma place_bounds (K : Law) : ∃ A k, 0 ≤ A ∧ 0 < k ∧ ∀ (c : ℝ) (R : EquivalenceCeiling.Row) (z1 z2 : ℝ), (∀ v₁ v₂, R = .failedBetween v₁ v₂ → z1 < z2) → ((∀ v₁ v₂, R ≠ .failedBetween v₁ v₂) → z1 = z2) → c ≤ R.term K (z1, z2) →
    ((∀ y, R ≠ .running y) → -((A + |c|) / k) ≤ z2) ∧ ((∀ y, R ≠ .failedBy y) → z1 ≤ (A + |c|) / k) := by
  obtain ⟨A, k, hA, hk, t1, t2, t3⟩ := tails K
  refine ⟨log A, k, log_nonneg hA, hk, fun c R z1 z2 h12 h11 hc => ?_⟩
  set Z := (log A + |c|) / k with hZ
  have kZ : k * Z = log A + |c| := by rw [hZ]; field_simp
  have lower : ∀ w, c ≤ log (K.F w) → -Z ≤ w := fun w hw => by
    have h1 := log_le_log (K.F_pos w) (t2 w)
    rw [log_mul (by linarith) (exp_pos _).ne', log_exp] at h1
    by_contra hc
    rw [not_le] at hc
    have := mul_lt_mul_of_pos_left hc hk
    linarith [neg_abs_le c]
  have upper : ∀ w, c ≤ log (K.S w) → w ≤ Z := fun w hw => by
    have h1 := log_le_log (K.S_pos w) (t3 w)
    rw [log_mul (by linarith) (exp_pos _).ne', log_exp] at h1
    by_contra hc
    rw [not_le] at hc
    have := mul_lt_mul_of_pos_left hc hk
    linarith [neg_abs_le c]
  cases R with
  | failedAt y =>
    have e := h11 fun _ _ h => by cases h
    have h3 := log_le_log (K.phi_pos _) (t1 z1)
    rw [Law.phi, log_exp, log_mul (by linarith) (exp_pos _).ne', log_exp] at h3
    have hc : c ≤ K.h z1 := hc
    have h4 : |z1| ≤ Z := by
      by_contra hn
      rw [not_le] at hn
      have := mul_lt_mul_of_pos_left hn hk
      linarith [neg_abs_le c]
    have h5 := abs_le.1 h4
    exact ⟨fun _ => by linarith, fun _ => h5.2⟩
  | failedBy y =>
    have e := h11 fun _ _ h => by cases h
    have := lower z1 hc
    exact ⟨fun _ => by linarith, fun h => absurd rfl (h y)⟩
  | running y => exact ⟨fun h => absurd rfl (h y), fun _ => upper z1 hc⟩
  | failedBetween v₁ v₂ =>
    have hlt := K.F_strictMono (h12 _ _ rfl)
    have hc : c ≤ log (K.F z2 - K.F z1) := hc
    exact ⟨fun _ => lower z2 (hc.trans (log_le_log (by linarith) (by linarith [K.F_nonneg z1]))),
      fun _ => upper z1 (hc.trans (log_le_log (by linarith) (by linarith [K.F_add_S z1, K.F_lt_one z2])))⟩

section Bounded

variable {n : ι → ℝ} (hn : ∀ i, 0 < n i) {u : ι → Seen} (hu : ∀ i, (u i).Legal)
include hn hu

/-- At a shape `be` a row that is part of a log-likelihood of at least `F` adds at least `-(A + B |log be|)`, for all `b` of a bounded range. -/
lemma each_keeps {I : Set ℝ} (hI : IsCompact I) (F : ℝ) : ∃ A B, 0 ≤ A ∧ 0 ≤ B ∧ ∀ a be b, 0 < be → b ∈ I → F ≤ logLik K n u a be b → ∀ i,
    -(A + B * |log be|) ≤ (u i).row.term K (a + be * ((u i).row.logs b).1, a + be * ((u i).row.logs b).2) := by
  classical
  have hm := moves (n := n) hu I
  obtain ⟨CC, hCC⟩ := hI.exists_bound_of_continuousOn hm.known
  obtain ⟨M, hM0, hM⟩ := term_top K
  have ex : ∀ i, 0 ≤ (u i).row.exact ∧ (u i).row.exact ≤ 1 := fun i => by cases u i <;> simp [Seen.row, EquivalenceCeiling.Row.exact]
  set W := ∑ i, n i with hW
  have W0 : 0 ≤ W := Finset.sum_nonneg fun i _ => (hn i).le
  set s := ∑ i, 1 / n i with hs
  have s0 : 0 ≤ s := Finset.sum_nonneg fun i _ => (one_div_pos.2 (hn i)).le
  refine ⟨s * (|F| + |CC| + W * M), s * W + 1, by positivity, by positivity, fun a be b hb hbI hF i => ?_⟩
  have top : ∀ j, (u j).row.exact * log be + (u j).row.term K (a + be * ((u j).row.logs b).1, a + be * ((u j).row.logs b).2) ≤ |log be| + M := fun j => by
    refine add_le_add ?_ (hM _ _ fun y₁ y₂ h => ?_)
    · have := mul_le_mul_of_nonneg_left (le_abs_self (log be)) (ex j).1
      have := mul_le_mul_of_nonneg_right (ex j).2 (abs_nonneg (log be)); linarith
    · have h2 := order_places hm hbI h
      have := mul_lt_mul_of_pos_left h2 hb; simp only; linarith
  rw [logLik_eq, ← Finset.add_sum_erase _ _ (Finset.mem_univ i)] at hF
  have h2 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ.erase i) => mul_le_mul_of_nonneg_left (top j) (hn j).le
  have h3 : ∑ j ∈ Finset.univ.erase i, n j * (|log be| + M) ≤ W * (|log be| + M) := by
    rw [hW, Finset.sum_mul]
    exact Finset.sum_le_univ_sum_of_nonneg fun j => mul_nonneg (hn j).le (by positivity)
  have h4 : ∑ i, n i * (u i).rate b ≤ |CC| := (le_abs_self _).trans ((hCC b hbI).trans (le_abs_self _))
  have h5 : (u i).row.exact * log be ≤ |log be| := by
    have := mul_le_mul_of_nonneg_left (le_abs_self (log be)) (ex i).1
    have := mul_le_mul_of_nonneg_right (ex i).2 (abs_nonneg (log be)); linarith
  set te := (u i).row.term K (a + be * ((u i).row.logs b).1, a + be * ((u i).row.logs b).2) with hte
  have h6 : -(|F| + |CC| + W * M + W * |log be|) ≤ n i * ((u i).row.exact * log be + te) := by linarith [neg_abs_le F]
  have h7 : 1 / n i ≤ s := Finset.single_le_sum (f := fun i => 1 / n i) (fun i _ => (one_div_pos.2 (hn i)).le) (Finset.mem_univ i)
  have h8 := mul_le_mul_of_nonneg_left h6 (one_div_pos.2 (hn i)).le
  have h9 : 1 / n i * (n i * ((u i).row.exact * log be + te)) = (u i).row.exact * log be + te := by have := (hn i).ne'; field_simp
  rw [h9] at h8
  have h10 : 1 / n i * (|F| + |CC| + W * M + W * |log be|) ≤ s * (|F| + |CC| + W * M + W * |log be|) := mul_le_mul_of_nonneg_right h7 (by positivity)
  linarith

/-- The places of a row are in order, or the same. -/
lemma places_order {a be b : ℝ} (hb : 0 < be) (i : ι) :
    (∀ v₁ v₂, (u i).row = .failedBetween v₁ v₂ → a + be * ((u i).row.logs b).1 < a + be * ((u i).row.logs b).2) ∧ ((∀ v₁ v₂, (u i).row ≠ .failedBetween v₁ v₂) → a + be * ((u i).row.logs b).1 = a + be * ((u i).row.logs b).2) := by
  refine ⟨fun v₁ v₂ h => ?_, fun h => ?_⟩
  · have := mul_lt_mul_of_pos_left (order_places (moves (n := n) hu univ) (mem_univ b) h) hb; linarith
  · cases hr : (u i).row with
    | failedBetween v₁ v₂ => exact absurd hr (h _ _)
    | _ => rfl

/-- The points as good as `F` with `b` in a bounded range lie in a box, if the shapes are bounded or no one effective age suits every row. -/
lemma boxed {e : ι} {ge : List ℝ} (he : u e = .failedAt ge) {I : Set ℝ} (hI : IsCompact I) {Bs : Set ℝ} (hB : BddAbove Bs ∨ ¬∃ b T, 0 < T ∧ ∀ i, (u i).Suits b T) (F : ℝ) :
    ∃ A lo hi, 0 < lo ∧ ∀ a be b, 0 < be → be ∈ Bs → b ∈ I → F ≤ logLik K n u a be b → |a| ≤ A ∧ lo ≤ be ∧ be ≤ hi := by
  classical
  have hm := moves (n := n) hu I
  have rowe : (u e).row = .failedAt fun b => log (effAge ge b) := by rw [he]; rfl
  obtain ⟨CC, hCC⟩ := hI.exists_bound_of_continuousOn hm.known
  obtain ⟨M, hM0, hM⟩ := term_top K
  obtain ⟨A0, B0, hA0, hB0, keep⟩ := each_keeps (K := K) hn hu hI F
  obtain ⟨A1, k, hA1, hk, places⟩ := place_bounds K
  obtain ⟨Y, hY⟩ := hI.exists_bound_of_continuousOn (hm.ages e)
  have ye : ∀ b ∈ I, |log (effAge ge b)| ≤ Y := fun b hb => by
    have := (norm_fst_le _).trans (hY b hb); rw [rowe] at this; exact this
  -- the shapes stay away from 0
  set N := failures n fun i => (u i).row with hN
  have N0 : 0 < N := by
    have ex0 : ∀ i, 0 ≤ (u i).row.exact := fun i => by cases u i <;> simp [Seen.row, EquivalenceCeiling.Row.exact]
    have ex1 : (u e).row.exact = 1 := by rw [rowe]; rfl
    exact Finset.sum_pos' (fun j _ => mul_nonneg (hn j).le (ex0 j)) ⟨e, Finset.mem_univ e, by change 0 < n e * (u e).row.exact; rw [ex1, mul_one]; exact hn e⟩
  set W := ∑ i, n i with hW
  set lo := exp ((F - CC - W * M) / N) with hlo
  have low : ∀ a be b, 0 < be → b ∈ I → F ≤ logLik K n u a be b → lo ≤ be := fun a be b hb hbI hF => by
    rw [logLik_eq] at hF
    have h1 : ∑ i, n i * ((u i).row.exact * log be + (u i).row.term K (a + be * ((u i).row.logs b).1, a + be * ((u i).row.logs b).2)) ≤ N * log be + W * M := by
      rw [hN, failures, hW, Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i _ => ?_
      have := mul_le_mul_of_nonneg_left (hM (u i).row (a + be * ((u i).row.logs b).1, a + be * ((u i).row.logs b).2) (places_order hn hu hb i).1) (hn i).le
      linarith
    have h2 := (le_abs_self _).trans (hCC b hbI)
    rw [hlo, ← le_log_iff_exp_le hb, div_le_iff₀ N0]; linarith
  -- and from infinity
  obtain ⟨hi, high⟩ : ∃ hi, ∀ a be b, 0 < be → be ∈ Bs → b ∈ I → F ≤ logLik K n u a be b → be ≤ hi := by
    rcases hB with ⟨hi, h⟩ | hno
    · exact ⟨hi, fun a be b _ hbe _ _ => h hbe⟩
    by_contra hc
    push Not at hc
    choose a be b hb _ hbI hF hbig using fun j : ℕ => hc (j + 1)
    have bt : Tendsto be atTop atTop := tendsto_atTop_mono (fun j => (hbig j).le) (tendsto_atTop_add_const_right _ 1 tendsto_natCast_atTop_atTop)
    obtain ⟨b1, _, φ, hφ, lim⟩ := hI.tendsto_subseq hbI
    have bt' := bt.comp hφ.tendsto_atTop
    -- how far a place can be out of a row's range, over the shape
    set D : ℝ → ℝ := fun be => (A1 + (A0 + B0 * |log be|)) / k with hD
    have Dt : Tendsto (fun j => D (be (φ j)) / be (φ j)) atTop (𝓝 0) := by
      have h1 : Tendsto (fun x : ℝ => ((A1 + A0) / x + B0 * (log x / x)) / k) atTop (𝓝 ((0 + B0 * 0) / k)) :=
        ((tendsto_const_nhds.div_atTop tendsto_id).add ((isLittleO_log_id_atTop.tendsto_div_nhds_zero).const_mul B0)).div_const k
      rw [mul_zero, add_zero, zero_div] at h1
      refine (h1.comp bt').congr' ?_
      filter_upwards [bt'.eventually_ge_atTop 1] with j hj
      have hj : (1 : ℝ) ≤ be (φ j) := hj
      have hj0 : (0 : ℝ) < be (φ j) := by linarith
      simp only [Function.comp, hD]
      rw [abs_of_nonneg (log_nonneg hj)]; field_simp; ring
    have at_row : ∀ i j, ((∀ y, (u i).row ≠ .running y) → -(a (φ j)) / be (φ j) - D (be (φ j)) / be (φ j) ≤ ((u i).row.logs (b (φ j))).2) ∧
        ((∀ y, (u i).row ≠ .failedBy y) → ((u i).row.logs (b (φ j))).1 ≤ -(a (φ j)) / be (φ j) + D (be (φ j)) / be (φ j)) := fun i j => by
      have hj := hb (φ j)
      obtain ⟨o1, o2⟩ := places_order hn hu (a := a (φ j)) (b := b (φ j)) hj i
      obtain ⟨p1, p2⟩ := places _ _ _ _ o1 o2 (keep _ _ _ hj (hbI _) (hF (φ j)) i)
      have e1 : |-(A0 + B0 * |log (be (φ j))|)| = A0 + B0 * |log (be (φ j))| := by rw [abs_neg, abs_of_nonneg (by positivity)]
      rw [e1] at p1 p2
      refine ⟨fun h => ?_, fun h => ?_⟩
      · rw [← sub_div, div_le_iff₀ hj]; have := p1 h; simp only [hD]; linarith
      · rw [← add_div, le_div_iff₀ hj]; have := p2 h; simp only [hD]; linarith
    have ages_to : ∀ i, Tendsto (fun j => (u i).row.logs (b (φ j))) atTop (𝓝 ((u i).row.logs b1)) := fun i =>
      ((((moves (n := n) hu univ).ages i).continuousAt univ_mem).tendsto).comp lim
    -- the places over the shape go to the failure's age
    have mt : Tendsto (fun j => -(a (φ j)) / be (φ j)) atTop (𝓝 (log (effAge ge b1))) := by
      have h1 : Tendsto (fun j => log (effAge ge (b (φ j)))) atTop (𝓝 (log (effAge ge b1))) := by
        have := (continuous_fst.tendsto _).comp (ages_to e); rw [rowe] at this; exact this
      have h2 := h1.sub Dt
      have h3 := h1.add Dt
      rw [sub_zero] at h2; rw [add_zero] at h3
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le h2 h3 (fun j => ?_) fun j => ?_
      · have := (at_row e j).2 fun y h => by rw [rowe] at h; cases h
        rw [rowe] at this; have : log (effAge ge (b (φ j))) ≤ _ := this; simp only; linarith
      · have := (at_row e j).1 fun y h => by rw [rowe] at h; cases h
        rw [rowe] at this; have : _ ≤ log (effAge ge (b (φ j))) := this; simp only; linarith
    have pe : 0 < effAge ge b1 := by have := hu e; rw [he] at this; exact effAge_pos this.1 this.2 b1
    refine hno ⟨b1, _, pe, fun i => ?_⟩
    have lowr : (∀ y, (u i).row ≠ .failedBy y) → ((u i).row.logs b1).1 ≤ log (effAge ge b1) := fun h => by
      have := le_of_tendsto_of_tendsto ((continuous_fst.tendsto _).comp (ages_to i)) (mt.add Dt) (Eventually.of_forall fun j => (at_row i j).2 h)
      rwa [add_zero] at this
    have upr : (∀ y, (u i).row ≠ .running y) → log (effAge ge b1) ≤ ((u i).row.logs b1).2 := fun h => by
      have := le_of_tendsto_of_tendsto (mt.sub Dt) ((continuous_snd.tendsto _).comp (ages_to i)) (Eventually.of_forall fun j => (at_row i j).1 h)
      rwa [sub_zero] at this
    have hi := hu i
    cases hr : u i with
    | failedAt g =>
      rw [hr] at lowr upr hi
      have p := effAge_pos hi.1 hi.2 b1
      exact le_antisymm ((log_le_log_iff p pe).1 (lowr fun y h => by cases h)) ((log_le_log_iff pe p).1 (upr fun y h => by cases h))
    | running g =>
      rw [hr] at lowr hi
      exact (log_le_log_iff (effAge_pos hi.1 hi.2 b1) pe).1 (lowr fun y h => by cases h)
    | failedBy g =>
      rw [hr] at upr hi
      exact (log_le_log_iff pe (effAge_pos hi.1 hi.2 b1)).1 (upr fun y h => by cases h)
    | failedBetween l r =>
      rw [hr] at lowr upr hi
      obtain ⟨p1, p2⟩ := goes_on_lt hi.1 hi.2.1 hi.2.2 b1
      exact ⟨(log_le_log_iff p1 pe).1 (lowr fun y h => by cases h), (log_le_log_iff pe (p1.trans p2)).1 (upr fun y h => by cases h)⟩
  -- and the place with them
  set lg := |log lo| + |log hi| with hlg
  refine ⟨(A1 + (A0 + B0 * lg)) / k + |hi| * Y, lo, hi, exp_pos _, fun a be b hb hbB hbI hF => ⟨?_, low a be b hb hbI hF, high a be b hb hbB hbI hF⟩⟩
  have l1 := low a be b hb hbI hF
  have l2 := high a be b hb hbB hbI hF
  have h1 : |log be| ≤ lg := by
    have a1 := log_le_log (exp_pos _) l1
    have a2 := log_le_log hb l2
    rw [abs_le]; exact ⟨by linarith [neg_abs_le (log lo), abs_nonneg (log hi)], by linarith [le_abs_self (log hi), abs_nonneg (log lo)]⟩
  obtain ⟨o1, o2⟩ := places_order hn hu (a := a) (b := b) hb e
  obtain ⟨p1, p2⟩ := places _ _ _ _ o1 o2 (keep _ _ _ hb hbI hF e)
  have p1 := p1 fun y h => by rw [rowe] at h; cases h
  have p2 := p2 fun y h => by rw [rowe] at h; cases h
  have e1 : |-(A0 + B0 * |log be|)| = A0 + B0 * |log be| := by rw [abs_neg, abs_of_nonneg (by positivity)]
  rw [e1, rowe] at p1 p2
  have p1 : -((A1 + (A0 + B0 * |log be|)) / k) ≤ a + be * log (effAge ge b) := p1
  have p2 : a + be * log (effAge ge b) ≤ (A1 + (A0 + B0 * |log be|)) / k := p2
  have h2 : (A1 + (A0 + B0 * |log be|)) / k ≤ (A1 + (A0 + B0 * lg)) / k := by gcongr
  have h3 : |be * log (effAge ge b)| ≤ |hi| * Y := by
    rw [abs_mul, abs_of_pos hb]; exact mul_le_mul (l2.trans (le_abs_self _)) (ye b hbI) (abs_nonneg _) (abs_nonneg _)
  have h4 := abs_le.1 h3
  rw [abs_le]; exact ⟨by linarith, by linarith⟩

end Bounded

/-! ## Far out -/

section Far

variable {n : ι → ℝ} (hn : ∀ i, 0 < n i) {u : ι → Seen} (hu : ∀ i, (u i).Legal)

/-- The failures at known ages, and their histories. -/
abbrev Fails (u : ι → Seen) := {i // ∃ g, u i = .failedAt g}

noncomputable def gapsOf (u : ι → Seen) (i : Fails u) : List ℝ := i.2.choose

lemma gapsOf_eq (u : ι → Seen) (i : Fails u) : u i.1 = .failedAt (gapsOf u i) := i.2.choose_spec

include hn hu

/-- The rest adds at most 0: the log-likelihood is at most that of the failures alone. -/
lemma le_failures [Fintype (Fails u)] {a be b : ℝ} (hb : 0 < be) :
    logLik K n u a be b ≤ density K (fun i : Fails u => n i.1) (ages (gapsOf u) b) (-a) be + known (fun i : Fails u => n i.1) (gapsOf u) b := by
  classical
  rw [logLik_eq, ← Finset.sum_add_distrib, density, known, ← Finset.sum_add_distrib]
  set f : ι → ℝ := fun i => n i * ((u i).row.exact * log be + (u i).row.term K (a + be * ((u i).row.logs b).1, a + be * ((u i).row.logs b).2)) + n i * (u i).rate b with hf
  have split : ∑ i, f i = ∑ i : Fails u, f i.1 + ∑ i : {i // ¬∃ g, u i = .failedAt g}, f i.1 := by
    convert (Fintype.sum_subtype_add_sum_subtype (fun i => ∃ g, u i = .failedAt g) f).symm
  have rest : ∑ i : {i // ¬∃ g, u i = .failedAt g}, f i.1 ≤ 0 := Finset.sum_nonpos fun i _ => by
    obtain ⟨i, hi⟩ := i
    have o := (places_order hn hu (a := a) (b := b) hb i).1
    simp only [hf]
    cases hr : u i with
    | failedAt g => exact absurd ⟨g, hr⟩ hi
    | running g =>
      simp only [Seen.row, Seen.rate, EquivalenceCeiling.Row.exact, zero_mul, zero_add, mul_zero, add_zero]
      exact mul_nonpos_of_nonneg_of_nonpos (hn i).le (log_nonpos (K.S_pos _).le (K.S_lt_one _).le)
    | failedBy g =>
      simp only [Seen.row, Seen.rate, EquivalenceCeiling.Row.exact, zero_mul, zero_add, mul_zero, add_zero]
      exact mul_nonpos_of_nonneg_of_nonpos (hn i).le (log_nonpos (K.F_nonneg _) (K.F_lt_one _).le)
    | failedBetween l r =>
      rw [hr] at o
      simp only [Seen.row, Seen.rate, EquivalenceCeiling.Row.exact, zero_mul, zero_add, mul_zero, add_zero]
      have h1 := K.F_strictMono (o _ _ rfl)
      refine mul_nonpos_of_nonneg_of_nonpos (hn i).le (log_nonpos (sub_nonneg.2 h1.le) ?_)
      have := K.F_lt_one (a + be * ((Seen.failedBetween l r).row.logs b).2)
      have := K.F_nonneg (a + be * ((Seen.failedBetween l r).row.logs b).1)
      simp only [Seen.row] at *; linarith
  rw [split]
  refine (add_le_of_nonpos_right rest).trans (le_of_eq (Finset.sum_congr rfl fun i _ => ?_))
  simp only [hf]
  rw [gapsOf_eq u i]
  simp only [Seen.row, Seen.rate, EquivalenceCeiling.Row.exact, EquivalenceCeiling.Row.logs, EquivalenceCeiling.Row.term, one_mul, ages]
  rw [show be * log (effAge (gapsOf u i) b) - -a = a + be * log (effAge (gapsOf u i) b) by ring]

end Far

/-! ## Theorem 7 -/

/-- From a bound on `b` the points as good as one place lie in a box, and there is a best one. -/
lemma best_from_far {n : ι → ℝ} (hn : ∀ i, 0 < n i) {u : ι → Seen} (hu : ∀ i, (u i).Legal) {e : ι} {ge : List ℝ} (he : u e = .failedAt ge) {Bs : Set ℝ} (hBc : IsClosed Bs) {b1 : ℝ} (h1 : b1 ∈ Bs) (h10 : 0 < b1)
    (hB : BddAbove Bs ∨ ¬∃ b T, 0 < T ∧ ∀ i, (u i).Suits b T) (far : ∃ L, ∀ a be b, 0 < be → be ∈ Bs → L < |b| → logLik K n u a be b < logLik K n u 0 b1 0) :
    ∃ a be b, be ∈ Bs ∧ 0 < be ∧ ∀ a' be' b', be' ∈ Bs → 0 < be' → logLik K n u a' be' b' ≤ logLik K n u a be b := by
  set F := logLik K n u 0 b1 0 with hF
  obtain ⟨L, far⟩ := far
  set I := Icc (-|L|) |L| with hI
  obtain ⟨A, lo, hi, hlo, box⟩ := boxed (K := K) hn hu he (isCompact_Icc (a := -|L|) (b := |L|)) hB F
  have inI : ∀ a be b, 0 < be → be ∈ Bs → F ≤ logLik K n u a be b → b ∈ I := fun a be b hb hbB h => by
    by_contra hc
    refine absurd (far a be b hb hbB ?_) (not_lt.2 h)
    by_contra h2
    exact hc (abs_le.1 ((not_lt.1 h2).trans (le_abs_self L)))
  set X : Set (ℝ × ℝ × ℝ) := Icc (-A) A ×ˢ ((Bs ∩ Icc lo hi) ×ˢ I) with hX
  have inX : ∀ a be b, 0 < be → be ∈ Bs → F ≤ logLik K n u a be b → (a, be, b) ∈ X := fun a be b hb hbB h => by
    obtain ⟨h2, h3, h4⟩ := box a be b hb hbB (inI a be b hb hbB h) h
    exact mk_mem_prod (abs_le.1 h2) (mk_mem_prod ⟨hbB, h3, h4⟩ (inI a be b hb hbB h))
  have hXc : IsCompact X := isCompact_Icc.prod ((isCompact_Icc.inter_left hBc).prod isCompact_Icc)
  have cont : ContinuousOn (fun t : ℝ × ℝ × ℝ => logLik K n u t.1 t.2.1 t.2.2) X := by
    have hc := cont_ell (K := K) (n := n) (x := fun _ (j : Fin 0) => j.elim0) (moves (n := n) hu I)
    have hmap : Continuous fun t : ℝ × ℝ × ℝ => (((t.1, fun j : Fin 0 => j.elim0), t.2) : (ℝ × (Fin 0 → ℝ)) × ℝ × ℝ) := by fun_prop
    refine (hc.comp hmap.continuousOn fun t ht => ?_).congr fun t _ => rfl
    have h2 := (mem_prod.1 ht).2
    exact ⟨hlo.trans_le (mem_prod.1 h2).1.2.1, (mem_prod.1 h2).2⟩
  obtain ⟨⟨a, be, b⟩, hin, hmax⟩ := hXc.exists_isMaxOn ⟨_, inX 0 b1 0 h10 h1 le_rfl⟩ cont
  have top : ∀ a' be' b', (a', be', b') ∈ X → logLik K n u a' be' b' ≤ logLik K n u a be b := fun a' be' b' h => isMaxOn_iff.1 hmax (a', be', b') h
  have h2 := (mem_prod.1 (mem_prod.1 hin).2).1
  refine ⟨a, be, b, h2.1, hlo.trans_le h2.2.1, fun a' be' b' hbB' hb' => ?_⟩
  by_cases h : F ≤ logLik K n u a' be' b'
  · exact top _ _ _ (inX _ _ _ hb' hbB' h)
  · exact (not_le.1 h).le.trans (top _ _ _ (inX 0 b1 0 h10 h1 le_rfl))

/-- What goes to minus infinity at both ends is below a number from some place on. -/
lemma far_of_ends {Top : ℝ → EReal} (h1 : Tendsto Top atTop (𝓝 ⊥)) (h2 : Tendsto Top atBot (𝓝 ⊥)) (F : ℝ) : ∃ L, ∀ b, L < |b| → Top b < F := by
  have hF : (⊥ : EReal) < (F : EReal) := EReal.bot_lt_coe F
  obtain ⟨u, hu⟩ := eventually_atTop.1 (h1.eventually (gt_mem_nhds hF))
  obtain ⟨v, hv⟩ := eventually_atBot.1 (h2.eventually (gt_mem_nhds hF))
  refine ⟨max u (-v), fun b hb => ?_⟩
  rcases lt_abs.1 hb with h | h
  · exact hu b ((le_max_left _ _).trans h.le)
  · exact hv b (by linarith [le_max_right u (-v)])

/-- **Theorem 7** of equivalence_ageing.rst (enough for a best answer; any censoring, no late entry). For an Exponential life there is a best answer if some failure's last gap is not its item's longest. For a Weibull, a LogNormal or a LogLogistic there is one if that is so, two failures have different
longest gaps, two have different numbers of gaps, and at no `b` does one effective age suit every row. (The Exponential is the Weibull's law `smallest` with the shape held at 1; the first statement is for any of the laws so held.) -/
theorem service_enough {n : ι → ℝ} (hn : ∀ i, 0 < n i) {u : ι → Seen} (hu : ∀ i, (u i).Legal) (hlast : ∃ e g, u e = .failedAt g ∧ ∃ x ∈ g, g.getLastD 0 < x) :
    (∃ a b, ∀ a' b', logLik K n u a' 1 b' ≤ logLik K n u a 1 b) ∧
      ((∃ i g m i' g' m', u i = .failedAt g ∧ u i' = .failedAt g' ∧ IsGreatest {x | x ∈ g} m ∧ IsGreatest {x | x ∈ g'} m' ∧ m ≠ m') → (∃ i g i' g', u i = .failedAt g ∧ u i' = .failedAt g' ∧ g.length ≠ g'.length) →
        (¬∃ b T, 0 < T ∧ ∀ i, (u i).Suits b T) → ∃ a be b, 0 < be ∧ ∀ a' be' b', 0 < be' → logLik K n u a' be' b' ≤ logLik K n u a be b) := by
  classical
  obtain ⟨e, ge, he, x0, hx0, hlt⟩ := hlast
  -- the failures by themselves
  haveI : Nonempty (Fails u) := ⟨⟨e, ge, he⟩⟩
  have nf : ∀ i : Fails u, 0 < n i.1 := fun i => hn i.1
  have gf : ∀ i : Fails u, gapsOf u i ≠ [] ∧ ∀ x ∈ gapsOf u i, 0 < x := fun i => by have := hu i.1; rw [gapsOf_eq u i] at this; exact this
  have same : ∀ {i g} (h : u i = .failedAt g), gapsOf u ⟨i, g, h⟩ = g := fun {i g} h => by
    have h1 := h.symm.trans (gapsOf_eq u ⟨i, g, h⟩)
    injection h1 with h1; exact h1.symm
  choose m hm hmax using fun i : Fails u => (gapsOf u i).toFinset.exists_max_image id (List.toFinset_nonempty_iff _ |>.2 (gf i).1)
  have hm' : ∀ i, m i ∈ gapsOf u i ∧ ∀ x ∈ gapsOf u i, x ≤ m i := fun i => ⟨List.mem_toFinset.1 (hm i), fun x hx => hmax i x (List.mem_toFinset.2 hx)⟩
  have last : ∀ i : Fails u, (gapsOf u i).getLastD 0 ∈ gapsOf u i := fun i => by
    rw [List.getLastD_eq_getLast?, List.getLast?_eq_getLast_of_ne_nil (gf i).1]; exact List.getLast_mem (gf i).1
  have E0 : 0 < ∑ i : Fails u, n i.1 * (m i - (gapsOf u i).getLastD 0) := by
    refine Finset.sum_pos' (fun i _ => mul_nonneg (nf i).le (sub_nonneg.2 ((hm' i).2 _ (last i)))) ⟨⟨e, ge, he⟩, Finset.mem_univ _, mul_pos (hn e) (sub_pos.2 ?_)⟩
    have h1 := (hm' ⟨e, ge, he⟩).2 x0
    rw [same he] at h1 ⊢
    exact hlt.trans_le (h1 hx0)
  have S0 : 0 < ∑ i : Fails u, n i.1 * (gapsOf u i).getLastD 0 := Finset.sum_pos (fun i _ => mul_pos (nf i) ((gf i).2 _ (last i))) Finset.univ_nonempty
  have N0 : 0 < ∑ i : Fails u, n i.1 := Finset.sum_pos (fun i _ => nf i) Finset.univ_nonempty
  constructor
  · -- the shape 1: the densities are bounded
    obtain ⟨M, _, hM⟩ := Surpyval.DirectSpacingsRows.exists_top K
    have kr : Tendsto (known (fun i : Fails u => n i.1) (gapsOf u)) atTop atBot := by
      obtain ⟨l, hl⟩ := known_right nf gf hm'
      have h1 := (line_log N0).2 (neg_neg_of_pos E0)
      refine (hl.add_atBot h1).congr fun b => ?_
      ring
    have kl : Tendsto (known (fun i : Fails u => n i.1) (gapsOf u)) atBot atBot := by
      obtain ⟨l, hl⟩ := known_left nf gf
      have h1 := (line_log N0).2 (neg_neg_of_pos S0)
      have h2 : Tendsto (fun c => known (fun i : Fails u => n i.1) (gapsOf u) (-c)) atTop atBot := (hl.add_atBot h1).congr fun c => by ring
      simpa [Function.comp_def] using h2.comp tendsto_neg_atBot_atTop
    obtain ⟨a, be, b, hbe, _, h⟩ := best_from_far (K := K) hn hu he (Bs := {1}) isClosed_singleton rfl one_pos (.inl bddAbove_singleton) (by
      set F := logLik K n u 0 1 0
      obtain ⟨v, hv⟩ := eventually_atTop.1 (kr.eventually_lt_atBot (F - (∑ i : Fails u, n i.1) * M))
      obtain ⟨w, hw⟩ := eventually_atBot.1 (kl.eventually_lt_atBot (F - (∑ i : Fails u, n i.1) * M))
      refine ⟨max v (-w), fun a be b hb hb1 hbig => ?_⟩
      obtain rfl : be = 1 := hb1
      have h1 := le_failures (K := K) hn hu (a := a) (b := b) one_pos
      have h2 : density K (fun i : Fails u => n i.1) (ages (gapsOf u) b) (-a) 1 ≤ (∑ i : Fails u, n i.1) * M := by
        rw [density, Finset.sum_mul]
        exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (by rw [log_one, zero_add]; exact hM _) (nf i).le
      have h3 : known (fun i : Fails u => n i.1) (gapsOf u) b < F - (∑ i : Fails u, n i.1) * M := by
        rcases lt_abs.1 hbig with h | h
        · exact hv b ((le_max_left _ _).trans h.le)
        · exact hw b (by linarith [le_max_right v (-w)])
      linarith)
    obtain rfl : be = 1 := hbe
    exact ⟨a, b, fun a' b' => h a' 1 b' rfl one_pos⟩
  · rintro ⟨i1, g1, m1, i2, g2, m2, e1, e2, hm1, hm2, hne⟩ ⟨j1, k1, j2, k2, f1, f2, hlen⟩ hno
    have by_spread := highest_bySpread (fun i : Fails u => nf i) (g := gapsOf u) K
    have mr : ∀ {i g m0} (h : u i = .failedAt g), IsGreatest {x | x ∈ g} m0 → m ⟨i, g, h⟩ = m0 := fun {i g m0} h hg => by
      have h1 := hm' ⟨i, g, h⟩
      rw [same h] at h1
      exact le_antisymm (hg.2 h1.1) (h1.2 _ hg.1)
    have right := (service_far_right_apart (fun i : Fails u => nf i) gf by_spread hm' ⟨⟨i1, g1, e1⟩, ⟨i2, g2, e2⟩, by rw [mr e1 hm1, mr e2 hm2]; exact hne⟩).2 E0
    have hlen' : (gapsOf u ⟨j1, k1, f1⟩).length ≠ (gapsOf u ⟨j2, k2, f2⟩).length := by rw [same f1, same f2]; exact hlen
    obtain ⟨gs, hgs⟩ := (differs_ends (g := gapsOf u) ⟨_, _, fun h => hlen' h.length_eq⟩).2
    have left := (service_far_left (fun i : Fails u => nf i) gf by_spread hgs).2 fun h => hlen' (h.1 _ _)
    obtain ⟨a, be, b, _, hb, h⟩ := best_from_far (K := K) hn hu he (Bs := univ) isClosed_univ (mem_univ 1) one_pos (.inr hno) (by
      obtain ⟨L, hL⟩ := far_of_ends right left (logLik K n u 0 1 0)
      refine ⟨L, fun a be b hb _ hbig => EReal.coe_lt_coe_iff.1 (lt_of_le_of_lt ?_ (hL b hbig))⟩
      refine le_trans (EReal.coe_le_coe_iff.2 (le_failures (K := K) hn hu (a := a) (b := b) hb)) ?_
      exact le_iSup (fun p : {p : ℝ × ℝ // 0 < p.2} => ((density K (fun i : Fails u => n i.1) (ages (gapsOf u) b) p.1.1 p.1.2 + known (fun i : Fails u => n i.1) (gapsOf u) b : ℝ) : EReal)) ⟨(-a, be), hb⟩)
    exact ⟨a, be, b, hb, fun a' be' b' hb' => h a' be' b' (mem_univ _) hb'⟩

end Surpyval.EquivalenceEnough

#print axioms Surpyval.EquivalenceEnough.service_enough
