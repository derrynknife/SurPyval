import SurpyvalProofs.NormalDirectAnyRows

/-!
# The Normal and the LogNormal in windows, without a search: the climb

Theorem 2 of `docs/proofs/normal_direct_any.rst`. In `θ = (k, h)` Newton's steps, halved, are taken from any start with `k > 0`. At the first step that is *cut*, that is, whose whole length would bring `k` to 0 or below, a lower end of `k` is looked for: from the `k` there go to a tenth of it, find the best
`h` with `k` held, and look at the slope in `k`; and so on until that is below 0. The climb goes on from that place, or from the place of the cut step if `F` is no higher there. From then on a cut step begins at 0.9 of what would bring `k` to 0.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.NormalDirectSteps

variable {S : Fall (Fin 2)} {θ θs : Fin 2 → ℝ}

/-! ## The best `h` at a held `k` -/

/-- `G` in `h` alone, with `k` held; without an edge. -/
def Fall.held (S : Fall (Fin 2)) (k : ℝ) : Fall (Fin 1) where
  G u := S.G ![k, u 0]
  g u := ![S.g ![k, u 0] 1]
  H u := !![S.H ![k, u 0] 1 1]
  v := 0
  edge := False

/-- `b` is the first number, and it stays above 0. -/
def Fall.First (S : Fall (Fin 2)) : Prop := S.v = Pi.single 0 1 ∧ S.edge

lemma Fall.First.dom (hF : S.First) (θ : Fin 2 → ℝ) : θ ∈ S.Dom ↔ 0 < θ 0 := by simp [Fall.Dom, hF.1, hF.2]

lemma pair_line (k : ℝ) (u h : Fin 1 → ℝ) (t : ℝ) : ![k, (u + t • h) 0] = ![k, u 0] + t • ![0, h 0] := by
  funext i; fin_cases i <;> simp

lemma held_smooth (hS : S.Smooth) (hF : S.First) {k : ℝ} (hk : 0 < k) : (S.held k).Smooth := by
  have mem : ∀ u : Fin 1 → ℝ, ![k, u 0] ∈ S.Dom := fun u => (hF.dom _).2 (by simpa using hk)
  have cd : ∀ u : Fin 1 → ℝ, ContDiffAt ℝ 1 (fun u : Fin 1 → ℝ => ![k, u 0]) u := fun u => by
    refine contDiffAt_pi.2 fun i => ?_
    fin_cases i
    · exact contDiffAt_const
    · show ContDiffAt ℝ 1 (fun u : Fin 1 → ℝ => u 0) u
      fun_prop
  refine ⟨fun u _ h => ?_, fun u _ h e => ?_, fun u _ i => ?_, fun u _ i j => ?_, fun u _ => ?_, fun u _ => ?_⟩
  · simp only [Fall.held, pair_line]
    refine (hS.d1 _ (mem u) ![0, h 0]).congr_deriv ?_
    simp [dotProduct, Fin.sum_univ_two]
  · simp only [Fall.held, pair_line]
    have a := hS.d2 _ (mem u) ![0, h 0] ![0, e 0]
    refine (a.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)).congr_deriv ?_
    · simp [dotProduct, Fin.sum_univ_two]
    · simp [dotProduct, mulVec, Fin.sum_univ_two]
  · fin_cases i
    exact (hS.cg _ (mem u) 1).comp u (cd u)
  · fin_cases i; fin_cases j
    exact (hS.cH _ (mem u) 1 1).comp u (cd u)
  · exact (ContinuousAt.comp (g := S.G) (f := fun u : Fin 1 → ℝ => ![k, u 0]) ((hS.cG _ (mem u)).continuousAt (S.isOpen_dom.mem_nhds (mem u))) (cd u).continuousAt).continuousWithinAt
  · refine Matrix.PosDef.of_dotProduct_mulVec_pos (by ext i j; fin_cases i; fin_cases j; simp [Fall.held]) fun h h0 => ?_
    have h1 : (![0, h 0] : Fin 2 → ℝ) ≠ 0 := fun e => h0 (by funext i; fin_cases i; simpa using congrFun e 1)
    have := hS.quad_pos (mem u) h1
    simpa [Fall.held, dotProduct, mulVec, Fin.sum_univ_two] using this

/-- There is a best `h` at every `k > 0`, if there is a lowest point at all. -/
lemma held_lowest (hS : S.Smooth) (hF : S.First) (hs : S.Lowest θs) {k : ℝ} (hk : 0 < k) : ∃ u, (S.held k).Lowest u := by
  have hH := held_smooth hS hF hk
  have dom : ∀ u, u ∈ (S.held k).Dom := fun u h => absurd h (by simp [Fall.held])
  obtain ⟨R, hR⟩ := hS.bounded_sublevel hs (S.G ![k, 0])
  have K : IsCompact {u | u ∈ (S.held k).Dom ∧ (S.held k).G u ≤ S.G ![k, 0]} := by
    refine fall_compact_of hH (R := R) (δ := 1) (fun u _ hu => ?_) one_pos fun _ _ _ _ h => absurd h (by simp [Fall.held])
    have := hR _ ((hF.dom _).2 (by simpa using hk)) hu
    refine le_trans ?_ this
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
    fin_cases i
    simpa using norm_le_pi_norm (![k, u 0] : Fin 2 → ℝ) 1
  obtain ⟨u, hu, hmin⟩ := K.exists_isMinOn ⟨0, dom 0, by simp [Fall.held]⟩ (hH.cG.mono fun _ h => h.1)
  refine ⟨u, dom u, fun u' _ => ?_⟩
  rcases le_total ((S.held k).G u') (S.G ![k, 0]) with h | h
  · exact hmin ⟨dom u', h⟩
  · exact hu.2.trans h

open Classical in
/-- The best `h` at the held `k`. -/
noncomputable def Fall.bestAt (S : Fall (Fin 2)) (k : ℝ) : ℝ := if h : ∃ u, (S.held k).Lowest u then h.choose 0 else 0

lemma bestAt_spec (hS : S.Smooth) (hF : S.First) (hs : S.Lowest θs) {k : ℝ} (hk : 0 < k) :
    (∀ y, S.G ![k, S.bestAt k] ≤ S.G ![k, y]) ∧ S.g ![k, S.bestAt k] 1 = 0 := by
  have hex := held_lowest hS hF hs hk
  have e : S.bestAt k = hex.choose 0 := dite_eq_left hex
  have hc := hex.choose_spec
  rw [e]
  refine ⟨fun y => by simpa [Fall.held] using hc.2 ![y] fun h => absurd h (by simp [Fall.held]), ?_⟩
  simpa [Fall.held] using congrFun ((held_smooth hS hF hk).slope_lowest hc) 0

/-- **Theorem 2**, the steps in `h` alone: they go to the best `h` at the held `k`, from any start. -/
theorem held_newton (hS : S.Smooth) (hF : S.First) (hs : S.Lowest θs) {k : ℝ} (hk : 0 < k) (u0 : Fin 1 → ℝ) : Tendsto (fun i => (S.held k).newton^[i] u0 0) atTop (𝓝 (S.bestAt k)) := by
  have hex := held_lowest hS hF hs hk
  have e : S.bestAt k = hex.choose 0 := dite_eq_left hex
  have a := ((held_smooth hS hF hk).fall_newton_seq (fun h => absurd h (by simp [Fall.held])) hex.choose_spec (x := fun i => (S.held k).newton^[i] u0) (fun h => absurd h (by simp [Fall.held]))
    fun i => Function.iterate_succ_apply' _ _ _).2
  rw [e]; exact (tendsto_pi_nhds.1 a) 0

/-! ## The lower end -/

/-- At the best `h` the slope in `k` is below 0 exactly below the best `k`. -/
lemma lower_iff (hS : S.Smooth) (hF : S.First) (hs : S.Lowest θs) {k : ℝ} (hk : 0 < k) : S.g ![k, S.bestAt k] 0 < 0 ↔ k < θs 0 := by
  obtain ⟨h1, h2⟩ := bestAt_spec hS hF hs hk
  set z : Fin 2 → ℝ := ![k, S.bestAt k] with hz
  have zD : z ∈ S.Dom := (hF.dom _).2 (by simpa [hz] using hk)
  have slope : ∀ θ, S.g z ⬝ᵥ (θ - z) = S.g z 0 * (θ 0 - k) := fun θ => by rw [dotProduct, Fin.sum_univ_two, h2, zero_mul, add_zero, Pi.sub_apply]; rfl
  constructor
  · intro h
    have a := hS.above_tangent' zD hs.1
    rw [slope] at a
    have b := hs.2 z zD
    by_contra hge
    have hge := not_lt.1 hge
    rcases hge.eq_or_lt with e | hlt
    · -- then the best `h` is that of the lowest point, where the slope is 0
      have c : S.G z ≤ S.G θs := by
        have : θs = ![k, θs 1] := by funext i; fin_cases i <;> simp [e]
        rw [this]; exact h1 _
      have : S.Lowest z := ⟨zD, fun θ' h' => c.trans (hs.2 θ' h')⟩
      rw [hS.slope_lowest this] at h; exact lt_irrefl _ h
    · nlinarith
  · intro h
    have ne : θs ≠ z := fun e => by rw [e] at h; simp [hz] at h
    have a := hS.above_tangent zD hs.1 ne
    rw [slope] at a
    have b := hs.2 z zD
    by_contra hge
    nlinarith [not_lt.1 hge]

/-- The place at the `j`-th tenth. -/
noncomputable def Fall.tenth (S : Fall (Fin 2)) (θ : Fin 2 → ℝ) (j : ℕ) : Fin 2 → ℝ := ![θ 0 / 10 ^ (j + 1), S.bestAt (θ 0 / 10 ^ (j + 1))]

/-- **Theorem 2**: the lower end is found in finitely many tenths. -/
theorem tenths_end (hS : S.Smooth) (hF : S.First) (hs : S.Lowest θs) (hθ : 0 < θ 0) : ∃ j, S.g (S.tenth θ j) 0 < 0 := by
  have ks := (hF.dom _).1 hs.1
  obtain ⟨j, hj⟩ := pow_unbounded_of_one_lt (θ 0 / θs 0) (show (1 : ℝ) < 10 by norm_num)
  refine ⟨j, (lower_iff hS hF hs (by positivity)).2 ?_⟩
  rw [div_lt_iff₀ ks] at hj
  rw [div_lt_iff₀ (by positivity), pow_succ]
  nlinarith [pow_pos (show (0 : ℝ) < 10 by norm_num) j]

open Classical in
/-- Where the climb goes on from after the first cut step. -/
noncomputable def Fall.restart (S : Fall (Fin 2)) (θ : Fin 2 → ℝ) : Fin 2 → ℝ :=
  if h : ∃ j, S.g (S.tenth θ j) 0 < 0 then if S.G θ ≤ S.G (S.tenth θ (Nat.find h)) then θ else S.tenth θ (Nat.find h) else θ

open Classical in
/-- One step of the climb: the place, and whether the lower end was found. -/
noncomputable def Fall.climb (S : Fall (Fin 2)) (q : (Fin 2 → ℝ) × Bool) : (Fin 2 → ℝ) × Bool :=
  if q.2 = false ∧ S.Cut q.1 then (S.restart q.1, true) else (S.newton q.1, q.2)

/-- After it no place that is as low has a lower `k` than the lower end. -/
lemma restart_compact (hS : S.Smooth) (hF : S.First) (hs : S.Lowest θs) (hθ : θ ∈ S.Dom) :
    S.restart θ ∈ S.Dom ∧ IsCompact {x | x ∈ S.Dom ∧ S.G x ≤ S.G (S.restart θ)} := by
  classical
  have k0 := (hF.dom _).1 hθ
  have hex := tenths_end hS hF hs k0
  set j := Nat.find hex with hj
  have hz := Nat.find_spec hex
  rw [← hj] at hz
  have kz : 0 < θ 0 / 10 ^ (j + 1) := by positivity
  set z := S.tenth θ j with hzd
  have z0 : z 0 = θ 0 / 10 ^ (j + 1) := by simp [hzd, Fall.tenth]
  have zD : z ∈ S.Dom := (hF.dom _).2 (by rw [z0]; exact kz)
  have e : S.restart θ = if S.G θ ≤ S.G z then θ else z := by rw [Fall.restart, dite_eq_left hex]
  have mem : S.restart θ ∈ S.Dom ∧ S.G (S.restart θ) ≤ S.G z := by
    rw [e]; split_ifs with h
    · exact ⟨hθ, h⟩
    · exact ⟨zD, le_rfl⟩
  refine ⟨mem.1, ?_⟩
  obtain ⟨R, hR⟩ := hS.bounded_sublevel hs (S.G (S.restart θ))
  refine fall_compact_of hS (fun x hx hc => hR x hx hc) kz fun x hx _ hc _ => ?_
  have h2 := (bestAt_spec hS hF hs kz).2
  have a := hS.above_tangent' zD hx
  have slope : S.g z ⬝ᵥ (x - z) = S.g z 0 * (x 0 - z 0) := by
    have : S.g z 1 = 0 := h2
    simp [dotProduct, Fin.sum_univ_two, this]
  rw [slope] at a
  rw [hF.1, single_dotProduct, one_mul, ← z0]
  by_contra hlt
  have := mul_pos_of_neg_of_neg hz (sub_neg.2 (not_le.1 hlt))
  linarith [mem.2]

/-- **Theorem 2**, for any such `Fall`: the climb goes to the lowest point from any start, and from some step on the whole step is taken and each distance is at most a constant times the square of the one before. -/
theorem climb_converges {Λ : ℝ} (hS : S.Smooth) (hF : S.First) (hΛ : 0 < Λ) (hT : S.Tame Λ) (hs : S.Lowest θs) {θ0 : Fin 2 → ℝ} (h0 : θ0 ∈ S.Dom) :
    (∀ i, (S.climb^[i] (θ0, false)).1 ∈ S.Dom) ∧ Tendsto (fun i => (S.climb^[i] (θ0, false)).1) atTop (𝓝 θs) ∧
      ∃ C N, ∀ i ≥ N, S.stepLen (S.climb^[i] (θ0, false)).1 = 1 ∧ (S.climb^[i + 1] (θ0, false)).1 = S.newton (S.climb^[i] (θ0, false)).1 ∧
        ‖(S.climb^[i + 1] (θ0, false)).1 - θs‖ ≤ C * ‖(S.climb^[i] (θ0, false)).1 - θs‖ ^ 2 := by
  classical
  set q : ℕ → (Fin 2 → ℝ) × Bool := fun i => S.climb^[i] (θ0, false) with hq
  have next : ∀ i, q (i + 1) = S.climb (q i) := fun i => Function.iterate_succ_apply' _ _ _
  -- from the step `M` on all steps are Newton's
  suffices H : ∃ M, (∀ i ≤ M, (q i).1 ∈ S.Dom) ∧ (∀ i ≥ M, (q (i + 1)).1 = S.newton (q i).1) ∧ (∀ i, (q (M + i)).1 ∈ S.Dom) ∧ Tendsto (fun i => (q (M + i)).1) atTop (𝓝 θs) by
    obtain ⟨M, a, b, c, d⟩ := H
    have t : Tendsto (fun i => (q i).1) atTop (𝓝 θs) := (tendsto_add_atTop_iff_nat M).1 (by simpa only [add_comm] using d)
    refine ⟨fun i => ?_, t, ?_⟩
    · rcases le_total i M with h | h
      · exact a i h
      · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le h; exact c j
    · obtain ⟨C, N, hN⟩ := hS.newton_ends hs (x := fun i => (q (M + i)).1) (fun i => b (M + i) (Nat.le_add_right _ _)) d
      refine ⟨C, M + N, fun i hi => ?_⟩
      obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le ((Nat.le_add_right M N).trans hi)
      obtain ⟨h1, h2⟩ := hN j (by omega)
      exact ⟨h1, b _ (Nat.le_add_right _ _), h2⟩
  by_cases hcut : ∃ i, S.Cut (q i).1 ∧ (q i).2 = false
  · -- the first cut step
    set M := Nat.find hcut with hM
    obtain ⟨c1, c2⟩ := Nat.find_spec hcut
    rw [← hM] at c1 c2
    have before : ∀ i ≤ M, (q i).2 = false ∧ (q i).1 ∈ S.Dom := fun i => by
      induction i with
      | zero => exact fun _ => ⟨rfl, h0⟩
      | succ i ih =>
        intro hi
        obtain ⟨a, b⟩ := ih (by omega)
        have no := Nat.find_min hcut (m := i) (by omega)
        have nc : ¬ S.Cut (q i).1 := fun h => no ⟨h, a⟩
        have e : q (i + 1) = (S.newton (q i).1, (q i).2) := by rw [next, Fall.climb, ite_eq_right fun h => nc h.2]
        rw [e]; exact ⟨a, (hS.newton_spec b).1⟩
    have e : q (M + 1) = (S.restart (q M).1, true) := by rw [next, Fall.climb, ite_eq_left ⟨c2, c1⟩]
    have after : ∀ j, (q (M + 1 + j)).2 = true := fun j => by
      induction j with
      | zero => rw [add_zero, e]
      | succ j ih => rw [← add_assoc, next, Fall.climb, ite_eq_right fun h => by rw [ih] at h; exact absurd h.1 (by simp)]; exact ih
    have newt : ∀ i ≥ M + 1, (q (i + 1)).1 = S.newton (q i).1 := fun i hi => by
      obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le hi
      rw [next, Fall.climb, ite_eq_right fun h => by rw [after j] at h; exact absurd h.1 (by simp)]
    obtain ⟨r1, r2⟩ := restart_compact hS hF hs (before M le_rfl).2
    have s1 : (q (M + 1)).1 = S.restart (q M).1 := by rw [e]
    obtain ⟨a, b⟩ := hS.fall_newton_from hs (x := fun i => (q (M + 1 + i)).1) (by simp only [add_zero]; rw [s1]; exact r1) (fun i => newt _ (Nat.le_add_right _ _)) (by simp only [add_zero]; rw [s1]; exact r2)
    refine ⟨M + 1, fun i hi => ?_, newt, a, b⟩
    rcases Nat.lt_or_ge i (M + 1) with h | h
    · exact (before i (by omega)).2
    · obtain rfl : i = M + 1 := le_antisymm hi h
      exact a 0
  · -- no step is cut
    push Not at hcut
    have all : ∀ i, (q i).2 = false := fun i => by
      induction i with
      | zero => rfl
      | succ i ih => rw [next, Fall.climb, ite_eq_right fun h => (hcut i h.2) h.1]; exact ih
    have nc : ∀ i, ¬ S.Cut (q i).1 := fun i h => hcut i h (all i)
    have newt : ∀ i, (q (i + 1)).1 = S.newton (q i).1 := fun i => by rw [next, Fall.climb, ite_eq_right fun h => nc i h.2]
    obtain ⟨a, b⟩ := hS.uncut_seq hΛ hT hs (x := fun i => (q i).1) h0 newt nc
    exact ⟨0, fun i _ => a i, fun i _ => newt i, fun i => by rw [zero_add]; exact a i, by simpa only [zero_add] using b⟩

end Surpyval.NormalDirectSteps

namespace Surpyval.NormalDirectAnyRows

open NormalDirectSteps

variable {ι : Type*} [Fintype ι] [Nonempty ι]

omit [Nonempty ι] in
lemma winFall_first (D : ι → WinRow) : (winFall D).First := ⟨rfl, trivial⟩

/-- There is a weight that no window has less of. -/
lemma exists_weight {D : ι → WinRow} (hD : ∀ i, (D i).Legal) : ∃ n > 0, ∀ i, n ≤ together D i := by
  classical
  have pos : ∀ i, 0 < together D i := fun i => by
    refine (hD i).1.trans_le ?_
    have := Finset.single_le_sum (f := fun j => if (D j).l = (D i).l ∧ (D j).r = (D i).r then (D j).n else 0) (fun j _ => by split_ifs; exacts [(hD j).1.le, le_rfl]) (Finset.mem_univ i)
    rw [ite_eq_left ⟨rfl, rfl⟩] at this
    exact this
  obtain ⟨i, hi⟩ := Finite.exists_min (together D)
  exact ⟨_, pos i, hi⟩

/-- The places of the climb. -/
noncomputable def winClimb (D : ι → WinRow) (θ0 : Fin 2 → ℝ) (i : ℕ) : Fin 2 → ℝ := ((winFall D).climb^[i] (θ0, false)).1

/-- **Theorem 2** of normal_direct_any.rst. If there is a best Normal the climb goes to it from any start with `k > 0`; from some step on the whole step is taken, and each distance is at most a constant times the square of the one before. -/
theorem normal_win_climb {D : ι → WinRow} (hD : ∀ i, (D i).Legal) {mu s : ℝ} (hbest : IsWinBest D mu s) {θ0 : Fin 2 → ℝ} (h0 : 0 < θ0 0) :
    (∀ i, 0 < winClimb D θ0 i 0) ∧ Tendsto (winClimb D θ0) atTop (𝓝 (toKH mu s)) ∧
      ∃ C N, ∀ i ≥ N, (winFall D).stepLen (winClimb D θ0 i) = 1 ∧ ‖winClimb D θ0 (i + 1) - toKH mu s‖ ≤ C * ‖winClimb D θ0 i - toKH mu s‖ ^ 2 := by
  obtain ⟨n, hn, hw⟩ := exists_weight hD
  obtain ⟨a, b, C, N, c⟩ := climb_converges (winFall_smooth hD) (winFall_first D) (lam_pos hn) (winFall_tame hD hn hw) ((win_best_iff hD hbest.1).1 hbest) ((win_dom_iff D _).2 h0)
  exact ⟨fun i => (win_dom_iff D _).1 (a i), b, C, N, fun i hi => ⟨(c i hi).1, (c i hi).2.2⟩⟩

/-- **Theorem 2** of normal_direct_any.rst, the lower end: from any `k > 0` it is found in finitely many tenths; and at each tenth the steps in `h` alone go to the best `h` there, from any start. -/
theorem normal_win_lower_end {D : ι → WinRow} (hD : ∀ i, (D i).Legal) {mu s : ℝ} (hbest : IsWinBest D mu s) {θ : Fin 2 → ℝ} (h0 : 0 < θ 0) :
    (∃ j, (winFall D).g ((winFall D).tenth θ j) 0 < 0) ∧
      ∀ k, 0 < k → (∀ y, (winFall D).G ![k, (winFall D).bestAt k] ≤ (winFall D).G ![k, y]) ∧ ∀ u0, Tendsto (fun i => ((winFall D).held k).newton^[i] u0 0) atTop (𝓝 ((winFall D).bestAt k)) := by
  have hS := winFall_smooth hD
  have low := (win_best_iff hD hbest.1).1 hbest
  exact ⟨tenths_end hS (winFall_first D) low h0, fun k hk => ⟨(bestAt_spec hS (winFall_first D) low hk).1, held_newton hS (winFall_first D) low hk⟩⟩

/-- **Theorem 2** of normal_direct_any.rst for the LogNormal: the same climb, on the logs of the ages. -/
theorem lognormal_win_climb {D : ι → AgeRow} (hD : ∀ i, (D i).Legal) {E : ι → WinRow} (hE : E = fun i => (D i).onLogs) {mu s : ℝ} (hbest : IsLognormWinBest D mu s) {θ0 : Fin 2 → ℝ} (h0 : 0 < θ0 0) :
    (∀ i, 0 < winClimb E θ0 i 0) ∧ Tendsto (winClimb E θ0) atTop (𝓝 (toKH mu s)) ∧
      ∃ C N, ∀ i ≥ N, (winFall E).stepLen (winClimb E θ0 i) = 1 ∧ ‖winClimb E θ0 (i + 1) - toKH mu s‖ ≤ C * ‖winClimb E θ0 i - toKH mu s‖ ^ 2 :=
  normal_win_climb (fun i => by rw [hE]; exact AgeRow.onLogs_legal (hD i)) (hE ▸ (lognorm_win_best hD hbest.1).1 hbest) h0

end Surpyval.NormalDirectAnyRows

#print axioms Surpyval.NormalDirectAnyRows.normal_win_climb
#print axioms Surpyval.NormalDirectAnyRows.normal_win_lower_end
#print axioms Surpyval.NormalDirectAnyRows.lognormal_win_climb
