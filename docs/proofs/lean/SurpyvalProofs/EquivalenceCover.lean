import SurpyvalProofs.EquivalenceCeiling
import SurpyvalProofs.EquivalenceModel

/-!
# What a cover proves

`docs/proofs/equivalence_ageing.rst`, Theorem 13. The free number `q` runs over a set `Q`; a cover is a finite number of ranges, each with a place at which the slopes in `a` and in the coefficients are 0 (Theorem 11), and its ceilings are the two numbers of Theorem 12.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceCover

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsRows Surpyval.EquivalenceCeiling Surpyval.EquivalenceModel

variable {K : Law} {ι : Type*} [Fintype ι] {p : ℕ} {n : ι → ℝ} {r : ι → EquivalenceCeiling.Row} {x : ι → Fin p → ℝ} {C : ℝ → ℝ}

/-- A place at which a row's terms are touched: its parameters, its number `q` and its value less the slopes times the places, the page's `B`. -/
structure Touch (p : ℕ) where
  a : ℝ
  g : Fin p → ℝ
  b : ℝ
  q : ℝ

/-- The slopes of the terms there. -/
noncomputable def Touch.rho (T : Touch p) (K : Law) (r : ι → EquivalenceCeiling.Row) (x : ι → Fin p → ℝ) (i : ι) : ℝ × ℝ := (r i).slope K ((r i).places (x i) T.a T.g T.b T.q)

/-- `B`. -/
noncomputable def Touch.height (T : Touch p) (K : Law) (n : ι → ℝ) (r : ι → EquivalenceCeiling.Row) (x : ι → Fin p → ℝ) : ℝ :=
  ∑ i, n i * ((r i).term K ((r i).places (x i) T.a T.g T.b T.q) - ((T.rho K r x i).1 * ((r i).places (x i) T.a T.g T.b T.q).1 + (T.rho K r x i).2 * ((r i).places (x i) T.a T.g T.b T.q).2))

/-- What Theorem 11 asks of it: a shape above 0, ages in order, and no slope in `a` or in a coefficient. -/
def Touch.Level (T : Touch p) (K : Law) (n : ι → ℝ) (r : ι → EquivalenceCeiling.Row) (x : ι → Fin p → ℝ) : Prop :=
  0 < T.b ∧ (∀ i, (r i).Legal T.q) ∧ ∑ i, n i * ((T.rho K r x i).1 + (T.rho K r x i).2) = 0 ∧ ∀ j, ∑ i, n i * ((T.rho K r x i).1 + (T.rho K r x i).2) * x i j = 0

/-- `S(q)` for it. -/
noncomputable def Touch.S (T : Touch p) (K : Law) (n : ι → ℝ) (r : ι → EquivalenceCeiling.Row) (x : ι → Fin p → ℝ) (q : ℝ) : ℝ := slopeSum n r (T.rho K r x) q

lemma touch_ceiling (hn : ∀ i, 0 ≤ n i) {T : Touch p} (hT : T.Level K n r x) {a b q : ℝ} {g : Fin p → ℝ} (hb : 0 < b) (hl : ∀ i, (r i).Legal q) :
    ell K n r x C a g b q ≤ T.height K n r x + failures n r * log b - b * T.S K n r x q + C q ∧
      (0 < T.S K n r x q → ell K n r x C a g b q ≤ T.height K n r x + failures n r * log (failures n r / T.S K n r x q) - failures n r + C q) :=
  equivalence_one_ceiling hn hT.1 hT.2.1 (T.rho K r x) (fun _ => rfl) hT.2.2.1 hT.2.2.2 _ rfl hb hl

/-- **Theorem 13** of equivalence_ageing.rst, its first statement. Let every number `q` of the model be in one of the ranges, and each range be settled: `S > 0` there and the ceiling of Theorem 11 is at most `5e-7` above the fit (by the two numbers of Theorem 12). Then no parameters are more than
`1e-6` above the fit. -/
theorem equivalence_cover_all {κ : Type*} (hn : ∀ i, 0 ≤ n i) {Q : Set ℝ} (hl : ∀ q ∈ Q, ∀ i, (r i).Legal q) {J : κ → Set ℝ} (hQ : Q ⊆ ⋃ k, J k) {T : κ → Touch p} (hT : ∀ k, (T k).Level K n r x) {fit : ℝ}
    (settled : ∀ k, ∀ q ∈ J k ∩ Q, 0 < (T k).S K n r x q ∧
      (T k).height K n r x + failures n r * log (failures n r / (T k).S K n r x q) - failures n r + C q ≤ fit + 5e-7) :
    ∀ a g b q, 0 < b → q ∈ Q → ell K n r x C a g b q ≤ fit + 1e-6 := by
  intro a g b q hb hq
  obtain ⟨k, hk⟩ := mem_iUnion.1 (hQ hq)
  obtain ⟨h1, h2⟩ := settled k q ⟨hk, hq⟩
  have := (touch_ceiling (C := C) hn (hT k) (a := a) (g := g) hb (hl q hq)).2 h1
  linarith

/-- What the pair of lines proves of a range where no failure has a known age: two touches, `S₂ > 0` there, and `S₁` of any sign. -/
noncomputable def Pair (T1 T2 : Touch p) (K : Law) (n : ι → ℝ) (r : ι → EquivalenceCeiling.Row) (x : ι → Fin p → ℝ) (q : ℝ) : ℝ :=
  open Classical in if T1.height K n r x < T2.height K n r x then
    T1.height K n r x + max (-T1.S K n r x q) 0 / (max (-T1.S K n r x q) 0 + T2.S K n r x q) * (T2.height K n r x - T1.height K n r x) else T2.height K n r x

/-- **Theorem 13** of equivalence_ageing.rst, its first statement, where no failure has a known age: each range is settled by a pair of touches (or by one, taken twice). -/
theorem equivalence_cover_all_unseen {κ : Type*} (hn : ∀ i, 0 ≤ n i) (hf : ∀ i y, r i ≠ .failedAt y) {Q : Set ℝ} (hl : ∀ q ∈ Q, ∀ i, (r i).Legal q) {J : κ → Set ℝ} (hQ : Q ⊆ ⋃ k, J k) {T1 T2 : κ → Touch p}
    (hT1 : ∀ k, (T1 k).Level K n r x) (hT2 : ∀ k, (T2 k).Level K n r x) {fit : ℝ} (settled : ∀ k, ∀ q ∈ J k ∩ Q, 0 < (T2 k).S K n r x q ∧ Pair (T1 k) (T2 k) K n r x q + C q ≤ fit + 5e-7) :
    ∀ a g b q, 0 < b → q ∈ Q → ell K n r x C a g b q ≤ fit + 1e-6 := by
  classical
  intro a g b q hb hq
  obtain ⟨k, hk⟩ := mem_iUnion.1 (hQ hq)
  obtain ⟨h1, h2⟩ := settled k q ⟨hk, hq⟩
  have hN : failures n r = 0 := Finset.sum_eq_zero fun i _ => by cases hr : r i <;> first | exact absurd hr (hf i _) | simp [EquivalenceCeiling.Row.exact]
  have l1 := (touch_ceiling (C := C) hn (hT1 k) (a := a) (g := g) hb (hl q hq)).1
  have l2 := (touch_ceiling (C := C) hn (hT2 k) (a := a) (g := g) hb (hl q hq)).1
  rw [hN, zero_mul, add_zero] at l1 l2
  obtain ⟨p1, p2⟩ := equivalence_pair_of_lines (B1 := (T1 k).height K n r x) (B2 := (T2 k).height K n r x) (S1 := (T1 k).S K n r x q) h1 hb
  have hm : ell K n r x C a g b q - C q ≤ min ((T1 k).height K n r x - b * (T1 k).S K n r x q) ((T2 k).height K n r x - b * (T2 k).S K n r x q) := le_min (by linarith) (by linarith)
  unfold Pair at h2
  split_ifs at h2 with h
  · have := p1 h; linarith
  · have := p2 (not_lt.1 h); linarith

/-! ## The points as good as the fit are bounded -/

/-- What `a` and the coefficients add to a row's places. -/
def shift (x : ι → Fin p → ℝ) (th : ℝ × (Fin p → ℝ)) (i : ι) : ℝ := th.1 + ∑ j, th.2 j * x i j

lemma cont_shift (i : ι) : Continuous fun th : ℝ × (Fin p → ℝ) => shift x th i := by unfold shift; fun_prop

lemma shift_smul (c : ℝ) (th : ℝ × (Fin p → ℝ)) (i : ι) : shift x (c • th) i = c * shift x th i := by
  simp only [shift, Prod.smul_fst, Prod.smul_snd, smul_eq_mul, Pi.smul_apply, mul_add, Finset.mul_sum, mul_assoc]

lemma shift_add (th d : ℝ × (Fin p → ℝ)) (i : ι) : shift x (th + d) i = shift x th i + shift x d i := by
  simp only [shift, Prod.fst_add, Prod.snd_add, Pi.add_apply, add_mul, Finset.sum_add_distrib]; ring

lemma ell_eq (th : ℝ × (Fin p → ℝ)) (b q : ℝ) : ell K n r x C th.1 th.2 b q =
    ∑ i, n i * ((r i).exact * log b + (r i).term K (shift x th i + b * ((r i).logs q).1, shift x th i + b * ((r i).logs q).2)) + C q := rfl

/-- Which way a row allows its places to go without end. -/
def Allows : EquivalenceCeiling.Row → ℝ → Prop
  | .failedAt _, u => u = 0
  | .failedBetween _ _, u => u = 0
  | .failedBy _, u => 0 ≤ u
  | .running _, u => u ≤ 0

/-- What a row adds is at most 0, or the top of the log density. -/
lemma term_top (K : Law) : ∃ M, 0 ≤ M ∧ ∀ (R : EquivalenceCeiling.Row) (z : ℝ × ℝ), (∀ y₁ y₂, R = .failedBetween y₁ y₂ → z.1 < z.2) → R.term K z ≤ M := by
  obtain ⟨M, h0, h⟩ := Surpyval.DirectSpacingsRows.exists_top K
  refine ⟨M, h0, fun R z hz => ?_⟩
  cases R with
  | failedAt y => exact h _
  | failedBy y => exact (log_nonpos (K.F_nonneg _) (K.F_lt_one _).le).trans h0
  | running y => exact (log_nonpos (K.S_pos _).le (by linarith [K.F_add_S z.1, K.F_nonneg z.1])).trans h0
  | failedBetween y₁ y₂ =>
    have := K.F_strictMono (hz _ _ rfl)
    exact (log_nonpos (by linarith) (by linarith [K.F_lt_one z.2, K.F_nonneg z.1])).trans h0

/-- A row that adds at least `c`, where `β y` is bounded, holds what `a` and the coefficients add on the sides on which it does not allow them to go. -/
lemma row_holds (K : Law) (c Y : ℝ) : ∃ Z, ∀ (R : EquivalenceCeiling.Row) (u y1 y2 : ℝ), |y1| ≤ Y → |y2| ≤ Y → (∀ v₁ v₂, R = .failedBetween v₁ v₂ → y1 < y2) → c ≤ R.term K (u + y1, u + y2) →
    ((∀ y, R ≠ .running y) → -Z ≤ u) ∧ ((∀ y, R ≠ .failedBy y) → u ≤ Z) := by
  obtain ⟨A, k, hA, hk, t1, t2, t3⟩ := tails K
  have lA : 0 ≤ log A := log_nonneg hA
  set Z := (log A + |c|) / k + Y with hZ
  have kZ : k * (Z - Y) = log A + |c| := by rw [hZ]; field_simp; ring
  have lower : ∀ w, c ≤ log (K.F w) → -(Z - Y) ≤ w := fun w hw => by
    have h1 := log_le_log (K.F_pos w) (t2 w)
    rw [log_mul (by linarith) (exp_pos _).ne', log_exp] at h1
    by_contra hc
    rw [not_le] at hc
    have := mul_lt_mul_of_pos_left hc hk
    linarith [neg_abs_le c]
  have upper : ∀ w, c ≤ log (K.S w) → w ≤ Z - Y := fun w hw => by
    have h1 := log_le_log (K.S_pos w) (t3 w)
    rw [log_mul (by linarith) (exp_pos _).ne', log_exp] at h1
    by_contra hc
    rw [not_le] at hc
    have := mul_lt_mul_of_pos_left hc hk
    linarith [neg_abs_le c]
  refine ⟨Z, fun R u y1 y2 h1 h2 h12 hc => ?_⟩
  have a1 := abs_le.1 h1
  have a2 := abs_le.1 h2
  cases R with
  | failedAt y =>
    have h3 := log_le_log (K.phi_pos _) (t1 (u + y1))
    rw [Law.phi, log_exp, log_mul (by linarith) (exp_pos _).ne', log_exp] at h3
    have hc : c ≤ K.h (u + y1) := hc
    have h4 : |u + y1| ≤ Z - Y := by
      by_contra hn
      rw [not_le] at hn
      have := mul_lt_mul_of_pos_left hn hk
      linarith [neg_abs_le c]
    have h5 := abs_le.1 h4
    exact ⟨fun _ => by linarith, fun _ => by linarith⟩
  | failedBy y =>
    have := lower _ hc
    exact ⟨fun _ => by linarith, fun h => absurd rfl (h y)⟩
  | running y =>
    have := upper _ hc
    exact ⟨fun h => absurd rfl (h y), fun _ => by linarith⟩
  | failedBetween v₁ v₂ =>
    have hlt := K.F_strictMono (show u + y1 < u + y2 by linarith [h12 _ _ rfl])
    have hc : c ≤ log (K.F (u + y2) - K.F (u + y1)) := hc
    have h3 := lower (u + y2) (hc.trans (log_le_log (by linarith) (by linarith [K.F_nonneg (u + y1)])))
    have h4 := upper (u + y1) (hc.trans (log_le_log (by linarith) (by linarith [K.F_add_S (u + y1), K.F_lt_one (u + y2)])))
    exact ⟨fun _ => by linarith, fun _ => by linarith⟩

/-- A row that allows a direction is nowhere lower along it. -/
lemma allows_up {R : EquivalenceCeiling.Row} {d : ℝ} (h : Allows R d) {z : ℝ × ℝ} {s : ℝ} (hs : 0 ≤ s) : R.term K z ≤ R.term K (z.1 + s * d, z.2 + s * d) := by
  cases R with
  | failedAt y => have h : d = 0 := h; simp [h]
  | failedBetween y₁ y₂ => have h : d = 0 := h; simp [h]
  | failedBy y => exact log_le_log (K.F_pos _) (K.F_strictMono.monotone (by have := mul_nonneg hs h; linarith))
  | running y =>
    have h : d ≤ 0 := h
    have h1 := K.F_strictMono.monotone (show z.1 + s * d ≤ z.1 by have := mul_nonpos_of_nonneg_of_nonpos hs h; linarith)
    exact log_le_log (K.S_pos _) (by simp only; linarith [K.F_add_S z.1, K.F_add_S (z.1 + s * d)])

/-- A place without slopes at which the second slope along every line is below 0: the page's positive definite second derivative. -/
def Touch.Firm (T : Touch p) (K : Law) (n : ι → ℝ) (r : ι → EquivalenceCeiling.Row) (x : ι → Fin p → ℝ) (C : ℝ → ℝ) : Prop :=
  T.Level K n r x ∧ ∀ d : ℝ × (Fin p → ℝ), d ≠ 0 → ∃ c < 0, Bent (fun s => ell K n r x C (T.a + s * d.1) (fun j => T.g j + s * d.2 j) T.b T.q) c

/-- No direction is allowed by every row. -/
lemma none_allowed (hn : ∀ i, 0 < n i) {T : Touch p} (hT : T.Firm K n r x C) {d : ℝ × (Fin p → ℝ)} (hd : d ≠ 0) : ¬∀ i, Allows (r i) (shift x d i) := by
  intro h
  obtain ⟨hL, hc⟩ := hT
  obtain ⟨c, hc0, f', h1, h2⟩ := hc d hd
  set f : ℝ → ℝ := fun s => ell K n r x C (T.a + s * d.1) (fun j => T.g j + s * d.2 j) T.b T.q with hf
  have e : ∀ s, f s = ell K n r x C ((T.a, T.g) + s • d).1 ((T.a, T.g) + s • d).2 T.b T.q := fun s => by
    simp only [hf, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; rfl
  -- along it nothing falls, and nothing is above the place itself
  have const : ∀ s, 0 ≤ s → f s = f 0 := fun s hs => by
    refine le_antisymm ?_ ?_
    · have h3 := (touch_ceiling (C := C) (fun i => (hn i).le) hL (a := T.a + s * d.1) (g := fun j => T.g j + s * d.2 j) hL.1 hL.2.1).1
      refine h3.trans (le_of_eq ?_)
      have e0 : f 0 = ∑ i, n i * ((r i).exact * log T.b + (r i).term K ((r i).places (x i) T.a T.g T.b T.q)) + C T.q := by simp only [hf, zero_mul, add_zero]; rfl
      rw [e0]
      have e1 : ∑ i, n i * ((T.rho K r x i).1 * ((r i).places (x i) T.a T.g T.b T.q).1 + (T.rho K r x i).2 * ((r i).places (x i) T.a T.g T.b T.q).2) = -T.b * T.S K n r x T.q := by
        have e2 : ∀ i, n i * ((T.rho K r x i).1 * ((r i).places (x i) T.a T.g T.b T.q).1 + (T.rho K r x i).2 * ((r i).places (x i) T.a T.g T.b T.q).2) =
            T.a * (n i * ((T.rho K r x i).1 + (T.rho K r x i).2)) + ∑ j, T.g j * (n i * ((T.rho K r x i).1 + (T.rho K r x i).2) * x i j) +
            T.b * (n i * ((T.rho K r x i).1 * ((r i).logs T.q).1 + (T.rho K r x i).2 * ((r i).logs T.q).2)) := fun i => by
          have : ∑ j, T.g j * (n i * ((T.rho K r x i).1 + (T.rho K r x i).2) * x i j) = (n i * ((T.rho K r x i).1 + (T.rho K r x i).2)) * ∑ j, T.g j * x i j := by
            rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
          rw [this]; simp only [EquivalenceCeiling.Row.places]; ring
        rw [Finset.sum_congr rfl fun i _ => e2 i, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, hL.2.2.1, Finset.sum_comm,
          Finset.sum_congr rfl fun j _ => by rw [← Finset.mul_sum, hL.2.2.2 j, mul_zero], ← Finset.mul_sum, Touch.S, slopeSum]
        simp
      have e3 : T.height K n r x = ∑ i, n i * (r i).term K ((r i).places (x i) T.a T.g T.b T.q) - -T.b * T.S K n r x T.q := by
        rw [Touch.height, ← e1, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
      rw [e3, failures, Finset.sum_mul]
      simp only [mul_add, Finset.sum_add_distrib, mul_assoc]; ring
    · rw [e, e, zero_smul, add_zero, ell_eq, ell_eq]
      refine add_le_add_left (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (add_le_add_right ?_ _) (hn i).le) _
      rw [shift_add, shift_smul]
      refine (allows_up (h i) (s := s) hs).trans (le_of_eq ?_)
      congr 1; ext <;> simp only <;> ring
  -- so its second slope is 0
  have z1 : ∀ᶠ s in 𝓝 (0 : ℝ), 0 < s → f' s = 0 := by
    filter_upwards [h1] with s hs h0
    have hs0 : HasDerivAt f 0 s := (hasDerivAt_const s (f 0)).congr_of_eventuallyEq (by filter_upwards [lt_mem_nhds h0] with t ht using const t ht.le)
    exact hs.unique hs0
  have z0 : f' 0 = 0 := by
    have hh := (h1.self_of_nhds).hasDerivWithinAt (s := Ici 0)
    have h3 : HasDerivWithinAt f 0 (Ici 0) 0 := (hasDerivWithinAt_const (0 : ℝ) (Ici 0) (f 0)).congr (fun s hs => const s hs) rfl
    exact (uniqueDiffOn_Ici (0 : ℝ) 0 self_mem_Ici).eq_deriv _ hh h3
  have h4 : HasDerivWithinAt f' 0 (Ici 0) 0 := by
    refine (hasDerivWithinAt_const (0 : ℝ) (Ici 0) (0 : ℝ)).congr_of_eventuallyEq ?_ z0
    filter_upwards [nhdsWithin_le_nhds z1, self_mem_nhdsWithin] with s h5 h6
    rcases (mem_Ici.1 h6).eq_or_lt with h7 | h7
    · rw [← h7, z0]
    · exact h5 h7
  have := (uniqueDiffOn_Ici (0 : ℝ) 0 self_mem_Ici).eq_deriv _ h2.hasDerivWithinAt h4
  linarith

/-- The logs of the ages move continuously with `q` on `I`, and those of an interval stay in order. -/
structure Moves (r : ι → EquivalenceCeiling.Row) (C : ℝ → ℝ) (I : Set ℝ) : Prop where
  ages : ∀ i, ContinuousOn (fun q => (r i).logs q) I
  known : ContinuousOn C I
  order : ∀ q ∈ I, ∀ i, (r i).Legal q

lemma order_places {I : Set ℝ} (hm : Moves r C I) {q : ℝ} (hq : q ∈ I) {i : ι} {y₁ y₂ : ℝ → ℝ} (h : r i = .failedBetween y₁ y₂) : ((r i).logs q).1 < ((r i).logs q).2 := by
  have := hm.order q hq i; rw [h] at this ⊢; exact this

/-- The points as good as `F`, with a shape of at most `hi`, have `a` and the coefficients bounded. -/
lemma level_bounded (hn : ∀ i, 0 < n i) {I : Set ℝ} (hI : IsCompact I) (hm : Moves r C I) {T : Touch p} (hT : T.Firm K n r x C) (F hi : ℝ) :
    ∃ R, ∀ (th : ℝ × (Fin p → ℝ)) (b q : ℝ), 0 < b → b ≤ hi → q ∈ I → F ≤ ell K n r x C th.1 th.2 b q → ‖th‖ ≤ R := by
  classical
  -- bounds
  obtain ⟨Y, hY⟩ : ∃ Y, ∀ i, ∀ q ∈ I, |((r i).logs q).1| ≤ Y ∧ |((r i).logs q).2| ≤ Y := by
    choose B hB using fun i => hI.exists_bound_of_continuousOn (hm.ages i)
    refine ⟨∑ i, |B i|, fun i q hq => ?_⟩
    have h1 := (hB i q hq).trans ((le_abs_self _).trans (Finset.single_le_sum (f := fun i => |B i|) (fun _ _ => abs_nonneg _) (Finset.mem_univ i)))
    exact ⟨(norm_fst_le _).trans h1, (norm_snd_le _).trans h1⟩
  obtain ⟨CC, hCC⟩ := hI.exists_bound_of_continuousOn hm.known
  obtain ⟨M, hM0, hM⟩ := term_top K
  set h1 := max hi 1 with hh1
  have h1p : 1 ≤ h1 := le_max_right _ _
  set top := log h1 + M with htop
  have top0 : 0 ≤ top := add_nonneg (log_nonneg h1p) hM0
  have rowtop : ∀ (i : ι) (th : ℝ × (Fin p → ℝ)) (b q : ℝ), 0 < b → b ≤ hi → q ∈ I → (r i).exact * log b + (r i).term K (shift x th i + b * ((r i).logs q).1, shift x th i + b * ((r i).logs q).2) ≤ top := fun i th b q hb hbh hq => by
    have h2 := hM (r i) (shift x th i + b * ((r i).logs q).1, shift x th i + b * ((r i).logs q).2) fun y₁ y₂ h => by
      have := mul_lt_mul_of_pos_left (order_places hm hq h) hb; simp only; linarith
    have h3 : (r i).exact * log b ≤ log h1 := by
      have : log b ≤ log h1 := log_le_log hb (hbh.trans (le_max_left _ _))
      cases r i <;> simp only [EquivalenceCeiling.Row.exact, one_mul, zero_mul] <;> first | exact this | exact log_nonneg h1p
    linarith
  set W := ∑ i, n i * top with hW
  -- each row keeps something
  set c : ι → ℝ := fun i => (F - CC - W) / n i - log h1 with hc
  have keep : ∀ (i : ι) (th : ℝ × (Fin p → ℝ)) (b q : ℝ), 0 < b → b ≤ hi → q ∈ I → F ≤ ell K n r x C th.1 th.2 b q → c i ≤ (r i).term K (shift x th i + b * ((r i).logs q).1, shift x th i + b * ((r i).logs q).2) := fun i th b q hb hbh hq hF => by
    rw [ell_eq, ← Finset.add_sum_erase _ _ (Finset.mem_univ i)] at hF
    have h2 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ.erase i) => mul_le_mul_of_nonneg_left (rowtop j th b q hb hbh hq) (hn j).le
    have h3 : ∑ j ∈ Finset.univ.erase i, n j * top ≤ W := Finset.sum_le_univ_sum_of_nonneg fun j => mul_nonneg (hn j).le top0
    have h4 : C q ≤ CC := (le_abs_self _).trans (hCC q hq)
    have h5 : (r i).exact * log b ≤ log h1 := by
      have : log b ≤ log h1 := log_le_log hb (hbh.trans (le_max_left _ _))
      cases r i <;> simp only [EquivalenceCeiling.Row.exact, one_mul, zero_mul] <;> first | exact this | exact log_nonneg h1p
    have h6 : (F - CC - W) / n i ≤ (r i).exact * log b + (r i).term K (shift x th i + b * ((r i).logs q).1, shift x th i + b * ((r i).logs q).2) := by
      rw [div_le_iff₀ (hn i)]; linarith
    simp only [hc]; linarith
  choose Z hZ using fun i => row_holds K (c i) (h1 * Y)
  have Zb : ∀ (i : ι) (th : ℝ × (Fin p → ℝ)) (b q : ℝ), 0 < b → b ≤ hi → q ∈ I → F ≤ ell K n r x C th.1 th.2 b q → ((∀ y, r i ≠ .running y) → -Z i ≤ shift x th i) ∧ ((∀ y, r i ≠ .failedBy y) → shift x th i ≤ Z i) := fun i th b q hb hbh hq hF => by
    have hbh1 : b ≤ h1 := hbh.trans (le_max_left _ _)
    have small : ∀ v : ℝ, |v| ≤ Y → |b * v| ≤ h1 * Y := fun v hv => by
      rw [abs_mul, abs_of_pos hb]; exact mul_le_mul hbh1 hv (abs_nonneg _) (by linarith)
    exact hZ i (r i) _ _ _ (small _ (hY i q hq).1) (small _ (hY i q hq).2) (fun v₁ v₂ h => mul_lt_mul_of_pos_left (order_places hm hq h) hb) (keep i th b q hb hbh hq hF)
  -- otherwise some direction is allowed by all
  by_contra hno
  push Not at hno
  choose th b q hb hbh hq hF hR using fun j : ℕ => hno (j + 1)
  have npos : ∀ j, 0 < ‖th j‖ := fun j => lt_trans (by positivity) (hR j)
  have big : Tendsto (fun j => ‖th j‖) atTop atTop := tendsto_atTop_mono (fun j => (hR j).le) (tendsto_atTop_add_const_right _ 1 tendsto_natCast_atTop_atTop)
  have unit : ∀ j, (‖th j‖⁻¹ • th j) ∈ Metric.sphere (0 : ℝ × (Fin p → ℝ)) 1 := fun j => by
    rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (npos j).ne']
  obtain ⟨d, hd, φ, hφ, lim⟩ := (isCompact_sphere (0 : ℝ × (Fin p → ℝ)) 1).tendsto_subseq unit
  have hd0 : d ≠ 0 := fun h => by rw [h] at hd; simp at hd
  refine none_allowed hn hT hd0 fun i => ?_
  have l1 : Tendsto (fun j => ‖th (φ j)‖⁻¹ * shift x (th (φ j)) i) atTop (𝓝 (shift x d i)) := by
    refine (((cont_shift (x := x) i).tendsto d).comp lim).congr fun j => ?_
    simp only [Function.comp, shift_smul]
  have l0 : ∀ z : ℝ, Tendsto (fun j => ‖th (φ j)‖⁻¹ * z) atTop (𝓝 0) := fun z => by
    simpa using ((tendsto_inv_atTop_zero.comp (big.comp hφ.tendsto_atTop)).mul_const z)
  have low : (∀ y, r i ≠ .running y) → 0 ≤ shift x d i := fun h => le_of_tendsto_of_tendsto (l0 (-Z i)) l1 (Eventually.of_forall fun j =>
    mul_le_mul_of_nonneg_left ((Zb i _ _ _ (hb _) (hbh _) (hq _) (hF (φ j))).1 h) (inv_pos.2 (npos _)).le)
  have high : (∀ y, r i ≠ .failedBy y) → shift x d i ≤ 0 := fun h => le_of_tendsto_of_tendsto l1 (l0 (Z i)) (Eventually.of_forall fun j =>
    mul_le_mul_of_nonneg_left ((Zb i _ _ _ (hb _) (hbh _) (hq _) (hF (φ j))).2 h) (inv_pos.2 (npos _)).le)
  cases hr : r i with
  | failedAt y => exact le_antisymm (high fun y h => by rw [hr] at h; cases h) (low fun y h => by rw [hr] at h; cases h)
  | failedBetween y₁ y₂ => exact le_antisymm (high fun y h => by rw [hr] at h; cases h) (low fun y h => by rw [hr] at h; cases h)
  | failedBy y => exact low fun y h => by rw [hr] at h; cases h
  | running y => exact high fun y h => by rw [hr] at h; cases h

/-! ## There is a best answer -/

/-- `θ`, `β` and `q` together. -/
lemma cont_ell {I : Set ℝ} (hm : Moves r C I) : ContinuousOn (fun t : (ℝ × (Fin p → ℝ)) × ℝ × ℝ => ell K n r x C t.1.1 t.1.2 t.2.1 t.2.2) {t | 0 < t.2.1 ∧ t.2.2 ∈ I} := by
  have hq : MapsTo (fun t : (ℝ × (Fin p → ℝ)) × ℝ × ℝ => t.2.2) {t | 0 < t.2.1 ∧ t.2.2 ∈ I} I := fun t ht => ht.2
  have cq : Continuous fun t : (ℝ × (Fin p → ℝ)) × ℝ × ℝ => t.2.2 := by fun_prop
  have cb : ContinuousOn (fun t : (ℝ × (Fin p → ℝ)) × ℝ × ℝ => t.2.1) {t | 0 < t.2.1 ∧ t.2.2 ∈ I} := by fun_prop
  have hF : Continuous K.F := cont_F K
  have hSc : Continuous K.S := by
    have : K.S = fun w => 1 - K.F w := by funext w; linarith [K.F_add_S w]
    rw [this]; fun_prop
  simp only [ell_eq]
  refine ContinuousOn.add (continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (ContinuousOn.add (continuousOn_const.mul (cb.log fun t ht => ht.1.ne')) ?_)) (hm.known.comp cq.continuousOn hq)
  have cs : ContinuousOn (fun t : (ℝ × (Fin p → ℝ)) × ℝ × ℝ => shift x t.1 i) {t | 0 < t.2.1 ∧ t.2.2 ∈ I} := ((cont_shift i).comp continuous_fst).continuousOn
  have cy := (hm.ages i).comp cq.continuousOn hq
  have c1 : ContinuousOn (fun t : (ℝ × (Fin p → ℝ)) × ℝ × ℝ => shift x t.1 i + t.2.1 * ((r i).logs t.2.2).1) {t | 0 < t.2.1 ∧ t.2.2 ∈ I} := cs.add (cb.mul cy.fst)
  have c2 : ContinuousOn (fun t : (ℝ × (Fin p → ℝ)) × ℝ × ℝ => shift x t.1 i + t.2.1 * ((r i).logs t.2.2).2) {t | 0 < t.2.1 ∧ t.2.2 ∈ I} := cs.add (cb.mul cy.snd)
  cases hr : r i with
  | failedAt y => rw [hr] at c1; exact K.smooth.continuous.comp_continuousOn c1
  | failedBy y => rw [hr] at c1; exact (hF.comp_continuousOn c1).log fun t _ => (K.F_pos _).ne'
  | running y => rw [hr] at c1; exact (hSc.comp_continuousOn c1).log fun t _ => (K.S_pos _).ne'
  | failedBetween y₁ y₂ =>
    rw [hr] at c1 c2
    refine ((hF.comp_continuousOn c2).sub (hF.comp_continuousOn c1)).log fun t ht => ?_
    have h := order_places hm ht.2 hr
    rw [hr] at h
    exact (sub_pos.2 (K.F_strictMono (by have := mul_lt_mul_of_pos_left h ht.1; linarith))).ne'

/-- If the points as good as the fit have shapes between two numbers above 0, there is a best answer. -/
lemma best_of_shapes (hn : ∀ i, 0 < n i) {Q I : Set ℝ} (hIQ : I ⊆ Q) (hI : IsCompact I) (hm : Moves r C I) {T : Touch p} (hT : T.Firm K n r x C) {F lo hi : ℝ} (hlo : 0 < lo)
    (hsh : ∀ th : ℝ × (Fin p → ℝ), ∀ b q, 0 < b → q ∈ I → F ≤ ell K n r x C th.1 th.2 b q → lo ≤ b ∧ b ≤ hi) (hout : ∀ th : ℝ × (Fin p → ℝ), ∀ b q, 0 < b → q ∈ Q → q ∉ I → ell K n r x C th.1 th.2 b q < F)
    (hfit : ∃ th : ℝ × (Fin p → ℝ), ∃ b q, 0 < b ∧ q ∈ Q ∧ F = ell K n r x C th.1 th.2 b q) :
    ∃ a g b q, 0 < b ∧ q ∈ Q ∧ ∀ a' g' b' q', 0 < b' → q' ∈ Q → ell K n r x C a' g' b' q' ≤ ell K n r x C a g b q := by
  obtain ⟨R, hR⟩ := level_bounded hn hI hm hT F hi
  set box : Set ((ℝ × (Fin p → ℝ)) × ℝ × ℝ) := Metric.closedBall 0 R ×ˢ (Icc lo hi ×ˢ I) with hbox
  have inbox : ∀ th : ℝ × (Fin p → ℝ), ∀ b q, 0 < b → q ∈ Q → F ≤ ell K n r x C th.1 th.2 b q → (th, b, q) ∈ box := fun th b q hb hq h => by
    have hqI : q ∈ I := by by_contra hc; exact absurd (hout th b q hb hq hc) (not_lt.2 h)
    have hs := hsh th b q hb hqI h
    exact mk_mem_prod (mem_closedBall_zero_iff.2 (hR th b q hb hs.2 hqI h)) (mk_mem_prod (mem_Icc.2 hs) hqI)
  obtain ⟨th0, b0, q0, hb0, hq0, hF0⟩ := hfit
  obtain ⟨⟨th, b, q⟩, hin, hmax⟩ := ((isCompact_closedBall _ _).prod (isCompact_Icc.prod hI)).exists_isMaxOn ⟨_, inbox th0 b0 q0 hb0 hq0 hF0.le⟩
    ((cont_ell (K := K) (n := n) (x := x) hm).mono fun t ht => ⟨hlo.trans_le (mem_Icc.1 (mem_prod.1 (mem_prod.1 ht).2).1).1, (mem_prod.1 (mem_prod.1 ht).2).2⟩)
  have top : ∀ (th' : ℝ × (Fin p → ℝ)) (b' q' : ℝ), (th', b', q') ∈ box → ell K n r x C th'.1 th'.2 b' q' ≤ ell K n r x C th.1 th.2 b q := fun th' b' q' h => isMaxOn_iff.1 hmax (th', b', q') h
  have hin1 : q ∈ I := (mem_prod.1 (mem_prod.1 hin).2).2
  have hin2 : lo ≤ b := (mem_Icc.1 (mem_prod.1 (mem_prod.1 hin).2).1).1
  refine ⟨th.1, th.2, b, q, hlo.trans_le hin2, hIQ hin1, fun a' g' b' q' hb' hq' => ?_⟩
  by_cases h : F ≤ ell K n r x C a' g' b' q'
  · exact top (a', g') b' q' (inbox (a', g') b' q' hb' hq' h)
  · have h1 := top th0 b0 q0 (inbox th0 b0 q0 hb0 hq0 hF0.le)
    rw [← hF0] at h1
    exact (not_le.1 h).le.trans h1

/-- What the ceilings say of the shapes of the points as good as `F`. -/
lemma shapes_of_cover {κ : Type*} [Fintype κ] (hn : ∀ i, 0 < n i) {I : Set ℝ} (hI : IsCompact I) (hm : Moves r C I) {J : κ → Set ℝ} (hJ : ∀ k, IsClosed (J k)) (hIJ : I ⊆ ⋃ k, J k) {T : κ → Touch p} (hT : ∀ k, (T k).Level K n r x)
    (hS : ∀ k, ∀ q ∈ J k ∩ I, 0 < (T k).S K n r x q) (F : ℝ) :
    ∃ hi, ∀ th : ℝ × (Fin p → ℝ), ∀ b q, 0 < b → q ∈ I → F ≤ ell K n r x C th.1 th.2 b q → b ≤ hi ∧ (0 < failures n r → ∃ lo > 0, (∀ th : ℝ × (Fin p → ℝ), ∀ b q, 0 < b → q ∈ I → F ≤ ell K n r x C th.1 th.2 b q → lo ≤ b)) := by
  have hN : 0 ≤ failures n r := Finset.sum_nonneg fun i _ => mul_nonneg (hn i).le (by cases r i <;> simp [EquivalenceCeiling.Row.exact])
  set N := failures n r with hNd
  obtain ⟨CC, hCC⟩ := hI.exists_bound_of_continuousOn hm.known
  have cS : ∀ k, ContinuousOn ((T k).S K n r x) I := fun k => by
    unfold Touch.S slopeSum
    exact (continuousOn_finsetSum _ fun i _ => continuousOn_const.mul ((continuousOn_const.mul (hm.ages i).fst).add (continuousOn_const.mul (hm.ages i).snd))).neg
  have least : ∀ k, ∃ s > 0, ∀ q ∈ J k ∩ I, s ≤ (T k).S K n r x q := fun k => by
    rcases (J k ∩ I).eq_empty_or_nonempty with h | h
    · exact ⟨1, one_pos, fun q hq => by rw [h] at hq; exact hq.elim⟩
    · obtain ⟨q, hq, hmin⟩ := (hI.inter_left (hJ k)).exists_isMinOn h ((cS k).mono inter_subset_right)
      exact ⟨_, hS k q hq, fun q' hq' => hmin hq'⟩
  choose s hs0 hs using least
  -- one line for each range
  have line : ∀ k, ∀ th : ℝ × (Fin p → ℝ), ∀ b q, 0 < b → q ∈ J k ∩ I → F ≤ ell K n r x C th.1 th.2 b q → F ≤ (T k).height K n r x + N * log b - b * s k + CC := fun k th b q hb hq h => by
    have h1 := (touch_ceiling (C := C) (fun i => (hn i).le) (hT k) (a := th.1) (g := th.2) hb (hm.order q hq.2)).1
    have h2 := mul_le_mul_of_nonneg_left (hs k q hq) hb.le
    have h3 := (le_abs_self _).trans (hCC q hq.2)
    linarith
  set H : κ → ℝ := fun k => 2 / s k * |(T k).height K n r x + N * log (2 * N / s k) + CC - F| with hH
  refine ⟨∑ k, H k, fun th b q hb hq h => ⟨?_, fun hN0 => ?_⟩⟩
  · obtain ⟨k, hk⟩ := mem_iUnion.1 (hIJ hq)
    have h1 := line k th b q hb ⟨hk, hq⟩ h
    have h2 : N * log b - b * (s k / 2) ≤ N * log (N / (s k / 2)) - N := best_shape hN (by have := hs0 k; positivity) hb
    have e : N / (s k / 2) = 2 * N / s k := by have := (hs0 k).ne'; field_simp
    rw [e] at h2
    have h3 : b ≤ H k := by
      rw [hH]; simp only
      rw [div_mul_eq_mul_div, le_div_iff₀ (hs0 k)]
      have := le_abs_self ((T k).height K n r x + N * log (2 * N / s k) + CC - F)
      linarith
    exact h3.trans (Finset.single_le_sum (f := H) (fun k _ => mul_nonneg (div_nonneg zero_le_two (hs0 k).le) (abs_nonneg _)) (Finset.mem_univ k))
  · set lo : ℝ := exp (-(∑ k, |(F - CC - (T k).height K n r x) / N|)) with hlo
    refine ⟨lo, exp_pos _, fun th b q hb hq h => ?_⟩
    obtain ⟨k, hk⟩ := mem_iUnion.1 (hIJ hq)
    have h1 := line k th b q hb ⟨hk, hq⟩ h
    have h2 := mul_pos hb (hs0 k)
    have h3 : (F - CC - (T k).height K n r x) / N ≤ log b := by rw [div_le_iff₀ hN0]; linarith
    rw [hlo, ← le_log_iff_exp_le hb]
    refine le_trans ?_ h3
    have h4 := neg_abs_le ((F - CC - (T k).height K n r x) / N)
    have h5 : |(F - CC - (T k).height K n r x) / N| ≤ ∑ k, |(F - CC - (T k).height K n r x) / N| := Finset.single_le_sum (f := fun k => |(F - CC - (T k).height K n r x) / N|) (fun _ _ => abs_nonneg _) (Finset.mem_univ k)
    linarith

/-- **Theorem 13** of equivalence_ageing.rst, its second statement. Let the numbers `q` with a point as good as the fit be in a closed and bounded range `I` inside the model, on which every age is above 0 (its log moves continuously); let the ranges of a cover of `I` each have a place without slopes and
`S > 0`; and at one place found let the second derivative be definite. Then, with an exact failure, there is a best answer. -/
theorem equivalence_cover_best {κ : Type*} [Fintype κ] (hn : ∀ i, 0 < n i) {Q I : Set ℝ} (hIQ : I ⊆ Q) (hI : IsCompact I) (hm : Moves r C I) {J : κ → Set ℝ} (hJ : ∀ k, IsClosed (J k)) (hIJ : I ⊆ ⋃ k, J k) {T : κ → Touch p}
    (hT : ∀ k, (T k).Level K n r x) (hS : ∀ k, ∀ q ∈ J k ∩ I, 0 < (T k).S K n r x q) {T0 : Touch p} (hT0 : T0.Firm K n r x C) (hf : ∃ i y, r i = .failedAt y) {a0 b0 q0 : ℝ} {g0 : Fin p → ℝ} (hb0 : 0 < b0) (hq0 : q0 ∈ Q)
    (hout : ∀ a g b q, 0 < b → q ∈ Q → q ∉ I → ell K n r x C a g b q < ell K n r x C a0 g0 b0 q0) :
    ∃ a g b q, 0 < b ∧ q ∈ Q ∧ ∀ a' g' b' q', 0 < b' → q' ∈ Q → ell K n r x C a' g' b' q' ≤ ell K n r x C a g b q := by
  have hN : 0 < failures n r := by
    obtain ⟨i, y, hi⟩ := hf
    exact Finset.sum_pos' (fun j _ => mul_nonneg (hn j).le (by cases r j <;> simp [EquivalenceCeiling.Row.exact])) ⟨i, Finset.mem_univ i, by rw [hi]; simpa [EquivalenceCeiling.Row.exact] using hn i⟩
  obtain ⟨hi, h⟩ := shapes_of_cover hn hI hm hJ hIJ hT hS (ell K n r x C a0 g0 b0 q0)
  have hq0I : q0 ∈ I := by by_contra hc; exact lt_irrefl _ (hout a0 g0 b0 q0 hb0 hq0 hc)
  obtain ⟨lo, hlo, hl⟩ := (h (a0, g0) b0 q0 hb0 hq0I le_rfl).2 hN
  exact best_of_shapes hn hIQ hI hm hT0 hlo (fun th b q hb hq hF => ⟨hl th b q hb hq hF, (h th b q hb hq hF).1⟩) (fun th b q hb hq hc => hout th.1 th.2 b q hb hq hc) ⟨(a0, g0), b0, q0, hb0, hq0, rfl⟩

/-- **Theorem 13** of equivalence_ageing.rst with no exact failure: the same, if besides the laws of the shape 0, which give one chance of failure whatever the age, are all below the fit. (At the shape 0 an interval has the chance 0, so that this asks something only where there is none.) -/
theorem equivalence_cover_best_unseen {κ : Type*} [Fintype κ] (hn : ∀ i, 0 < n i) {Q I : Set ℝ} (hIQ : I ⊆ Q) (hI : IsCompact I) (hm : Moves r C I) {J : κ → Set ℝ} (hJ : ∀ k, IsClosed (J k)) (hIJ : I ⊆ ⋃ k, J k) {T : κ → Touch p}
    (hT : ∀ k, (T k).Level K n r x) (hS : ∀ k, ∀ q ∈ J k ∩ I, 0 < (T k).S K n r x q) {T0 : Touch p} (hT0 : T0.Firm K n r x C) (hf : ∀ i y, r i ≠ .failedAt y) {a0 b0 q0 : ℝ} {g0 : Fin p → ℝ} (hb0 : 0 < b0) (hq0 : q0 ∈ Q)
    (hout : ∀ a g b q, 0 < b → q ∈ Q → q ∉ I → ell K n r x C a g b q < ell K n r x C a0 g0 b0 q0)
    (hflat : (∀ i y₁ y₂, r i ≠ .failedBetween y₁ y₂) → ∀ (th : ℝ × (Fin p → ℝ)), ∀ q ∈ I, ∑ i, n i * (r i).term K (shift x th i, shift x th i) + C q < ell K n r x C a0 g0 b0 q0) :
    ∃ a g b q, 0 < b ∧ q ∈ Q ∧ ∀ a' g' b' q', 0 < b' → q' ∈ Q → ell K n r x C a' g' b' q' ≤ ell K n r x C a g b q := by
  set F := ell K n r x C a0 g0 b0 q0 with hFd
  obtain ⟨hi, h⟩ := shapes_of_cover hn hI hm hJ hIJ hT hS F
  have hq0I : q0 ∈ I := by by_contra hc; exact lt_irrefl _ (hout a0 g0 b0 q0 hb0 hq0 hc)
  obtain ⟨R, hR⟩ := level_bounded hn hI hm hT0 F hi
  -- the shapes stay away from 0
  obtain ⟨lo, hlo, hl⟩ : ∃ lo > 0, ∀ th : ℝ × (Fin p → ℝ), ∀ b q, 0 < b → q ∈ I → F ≤ ell K n r x C th.1 th.2 b q → lo ≤ b := by
    by_contra hno
    push Not at hno
    choose th b q hb hq hF hsm using fun j : ℕ => hno (1 / ((j : ℝ) + 1)) (by positivity)
    have b0' : Tendsto b atTop (𝓝 0) := squeeze_zero (fun j => (hb j).le) (fun j => (hsm j).le) tendsto_one_div_add_atTop_nhds_zero_nat
    have mem : ∀ j, (th j, q j) ∈ Metric.closedBall (0 : ℝ × (Fin p → ℝ)) R ×ˢ I := fun j =>
      mk_mem_prod (mem_closedBall_zero_iff.2 (hR (th j) (b j) (q j) (hb j) (h (th j) (b j) (q j) (hb j) (hq j) (hF j)).1 (hq j) (hF j))) (hq j)
    obtain ⟨⟨t, q1⟩, hin, φ, hφ, lim⟩ := ((isCompact_closedBall _ _).prod hI).tendsto_subseq mem
    have lt : Tendsto (fun j => th (φ j)) atTop (𝓝 t) := (continuous_fst.tendsto _).comp lim
    have lq : Tendsto (fun j => q (φ j)) atTop (𝓝[I] q1) := tendsto_nhdsWithin_iff.2 ⟨(continuous_snd.tendsto _).comp lim, Eventually.of_forall fun j => hq _⟩
    have ly : ∀ i, Tendsto (fun j => (r i).logs (q (φ j))) atTop (𝓝 ((r i).logs q1)) := fun i => (hm.ages i q1 hin.2).tendsto.comp lq
    have lb : Tendsto (fun j => b (φ j)) atTop (𝓝 0) := b0'.comp hφ.tendsto_atTop
    have l1 : ∀ i, Tendsto (fun j => shift x (th (φ j)) i + b (φ j) * ((r i).logs (q (φ j))).1) atTop (𝓝 (shift x t i)) := fun i => by
      simpa using (((cont_shift (x := x) i).tendsto t).comp lt).add (lb.mul ((continuous_fst.tendsto _).comp (ly i)))
    have l2 : ∀ i, Tendsto (fun j => shift x (th (φ j)) i + b (φ j) * ((r i).logs (q (φ j))).2) atTop (𝓝 (shift x t i)) := fun i => by
      simpa using (((cont_shift (x := x) i).tendsto t).comp lt).add (lb.mul ((continuous_snd.tendsto _).comp (ly i)))
    have lC : Tendsto (fun j => C (q (φ j))) atTop (𝓝 (C q1)) := (hm.known q1 hin.2).tendsto.comp lq
    have ex0 : ∀ i, (r i).exact = 0 := fun i => by cases hr : r i <;> first | exact absurd hr (hf i _) | rfl
    have hF' : ∀ j, F ≤ ∑ i, n i * (r i).term K (shift x (th (φ j)) i + b (φ j) * ((r i).logs (q (φ j))).1, shift x (th (φ j)) i + b (φ j) * ((r i).logs (q (φ j))).2) + C (q (φ j)) := fun j => by
      have := hF (φ j); rw [ell_eq] at this; simpa only [ex0, zero_mul, zero_add] using this
    have cF := cont_F K
    by_cases hint : ∀ i y₁ y₂, r i ≠ .failedBetween y₁ y₂
    · -- no interval: the limit is a law of the shape 0
      have lim' : Tendsto (fun j => ∑ i, n i * (r i).term K (shift x (th (φ j)) i + b (φ j) * ((r i).logs (q (φ j))).1, shift x (th (φ j)) i + b (φ j) * ((r i).logs (q (φ j))).2) + C (q (φ j))) atTop
          (𝓝 (∑ i, n i * (r i).term K (shift x t i, shift x t i) + C q1)) := by
        refine (tendsto_finsetSum _ fun i _ => Tendsto.const_mul _ ?_).add lC
        have a1 := l1 i
        cases hr : r i with
        | failedAt y => exact absurd hr (hf i y)
        | failedBetween y₁ y₂ => exact absurd hr (hint i _ _)
        | failedBy y => rw [hr] at a1; exact ((cF.tendsto _).comp a1).log (K.F_pos _).ne'
        | running y =>
          rw [hr] at a1
          have cS : Continuous K.S := by
            have : K.S = fun w => 1 - K.F w := by funext w; linarith [K.F_add_S w]
            rw [this]; fun_prop
          exact ((cS.tendsto _).comp a1).log (K.S_pos _).ne'
      exact absurd (hflat hint t q1 hin.2) (not_lt.2 (ge_of_tendsto lim' (Eventually.of_forall hF')))
    · -- an interval's chance goes to 0
      push Not at hint
      obtain ⟨e, y₁, y₂, he⟩ := hint
      obtain ⟨M, hM0, hM⟩ := term_top K
      have ord : ∀ i j, ∀ v₁ v₂, r i = .failedBetween v₁ v₂ → shift x (th (φ j)) i + b (φ j) * ((r i).logs (q (φ j))).1 < shift x (th (φ j)) i + b (φ j) * ((r i).logs (q (φ j))).2 := fun i j v₁ v₂ hv => by
        have := mul_lt_mul_of_pos_left (order_places hm (hq (φ j)) hv) (hb (φ j)); linarith
      have gone : Tendsto (fun j => (r e).term K (shift x (th (φ j)) e + b (φ j) * ((r e).logs (q (φ j))).1, shift x (th (φ j)) e + b (φ j) * ((r e).logs (q (φ j))).2)) atTop atBot := by
        have h1 := ((cF.tendsto _).comp (l2 e)).sub ((cF.tendsto _).comp (l1 e))
        rw [sub_self] at h1
        have h2 : Tendsto (fun j => K.F (shift x (th (φ j)) e + b (φ j) * ((r e).logs (q (φ j))).2) - K.F (shift x (th (φ j)) e + b (φ j) * ((r e).logs (q (φ j))).1)) atTop (𝓝[>] 0) :=
          tendsto_nhdsWithin_iff.2 ⟨h1, Eventually.of_forall fun j => mem_Ioi.2 (sub_pos.2 (K.F_strictMono (ord e j _ _ he)))⟩
        rw [he] at h2 ⊢; exact tendsto_log_nhdsGT_zero.comp h2
      have total : Tendsto (fun j => n e * (r e).term K (shift x (th (φ j)) e + b (φ j) * ((r e).logs (q (φ j))).1, shift x (th (φ j)) e + b (φ j) * ((r e).logs (q (φ j))).2) + (∑ i, n i * M + (|C q1| + 1))) atTop atBot :=
        tendsto_atBot_add_const_right _ _ (gone.const_mul_atBot (hn e))
      obtain ⟨j, h1, h2⟩ := ((total.eventually_lt_atBot F).and (lC.eventually (gt_mem_nhds (show C q1 < |C q1| + 1 by linarith [le_abs_self (C q1)])))).exists
      have h3 := hF' j
      classical
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ e)] at h3
      have h4 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ.erase e) => mul_le_mul_of_nonneg_left (hM (r i) (shift x (th (φ j)) i + b (φ j) * ((r i).logs (q (φ j))).1, shift x (th (φ j)) i + b (φ j) * ((r i).logs (q (φ j))).2) (ord i j)) (hn i).le
      have h5 : ∑ i ∈ Finset.univ.erase e, n i * M ≤ ∑ i, n i * M := Finset.sum_le_univ_sum_of_nonneg fun i => mul_nonneg (hn i).le hM0
      linarith
  exact best_of_shapes hn hIQ hI hm hT0 hlo (fun th b q hb hq hF => ⟨hl th b q hb hq hF, (h th b q hb hq hF).1⟩) (fun th b q hb hq hc => hout th.1 th.2 b q hb hq hc) ⟨(a0, g0), b0, q0, hb0, hq0, rfl⟩

end Surpyval.EquivalenceCover

#print axioms Surpyval.EquivalenceCover.equivalence_cover_all
#print axioms Surpyval.EquivalenceCover.equivalence_cover_all_unseen
#print axioms Surpyval.EquivalenceCover.equivalence_cover_best
#print axioms Surpyval.EquivalenceCover.equivalence_cover_best_unseen
