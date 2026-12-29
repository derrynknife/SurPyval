import SurpyvalProofs.FrailtyLate

/-!
# Shared frailty: late entry by groups, a best answer

Theorems 20 and 21 of `docs/proofs/frailty.rst`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails Surpyval.FrailtyLate

namespace Surpyval.FrailtyLateBest

set_option linter.unusedSectionVars false

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Late κ ι γ F)

/-- The hazard of a group after its entries: `H_g - A_g`. -/
noncomputable def since (φ : κ → ℝ) (g : γ) : ℝ := d.hazard φ g - d.entries φ g

/-- The constant that a late entry costs. -/
noncomputable def cost (m : ι) : ℝ := (d.lag m).elim 0 fun l => |log (1 + l)| + |log l| + log 2

lemma cost_nonneg (m : ι) : 0 ≤ cost d m := by
  unfold cost; cases d.lag m with
  | none => exact le_rfl
  | some l => have := log_nonneg (one_le_two : (1 : ℝ) ≤ 2); simp only [Option.elim_some]; positivity

lemma atom_pos (φ : κ → ℝ) (m : ι) : 0 < d.atom φ m := exp_pos _

/-- What a unit's hazard is after its entry. -/
lemma unit_since {φ : κ → ℝ} (hφ : φ ∈ d.region) (m : ι) : 0 < d.atom φ m - d.enter φ m ∧
    0 ≤ d.enter φ m ∧ (d.lag m = none → d.enter φ m = 0) ∧
    log (d.atom φ m) + min 0 (log (d.rate φ)) ≤ log (d.atom φ m - d.enter φ m) + cost d m ∧
    log (d.atom φ m) + log (d.rate φ) ≤ log (d.atom φ m - d.enter φ m) + cost d m + max 0 (log (d.rate φ)) := by
  have b0 : 0 < d.rate φ := hφ
  have a0 := atom_pos d φ m
  have ln2 := log_nonneg (one_le_two : (1 : ℝ) ≤ 2)
  unfold Late.enter cost
  cases h : d.lag m with
  | none =>
    simp only [Option.elim_none, sub_zero, add_zero]
    exact ⟨a0, le_rfl, fun _ => trivial, by linarith [min_le_left 0 (log (d.rate φ))], by linarith [le_max_right 0 (log (d.rate φ))]⟩
  | some l =>
    have l0 := d.lag_pos m l h
    simp only [Option.elim_some]
    have x0 : 0 < l * d.rate φ := by positivity
    have e1 : exp (-(l * d.rate φ)) < 1 := exp_lt_one_iff.mpr (by linarith)
    have e2 : l * d.rate φ / (1 + l * d.rate φ) ≤ 1 - exp (-(l * d.rate φ)) := by
      have := add_one_le_exp (l * d.rate φ)
      rw [exp_neg, div_le_iff₀ (by positivity), sub_mul, one_mul]
      have : (exp (l * d.rate φ))⁻¹ * (1 + l * d.rate φ) ≤ 1 := by
        rw [inv_mul_le_iff₀ (exp_pos _)]; linarith
      linarith
    have key : log (d.atom φ m) + log l + log (d.rate φ) - log (1 + l * d.rate φ) ≤
        log (d.atom φ m - d.atom φ m * exp (-(l * d.rate φ))) := by
      have h1 : d.atom φ m * (l * d.rate φ / (1 + l * d.rate φ)) ≤ d.atom φ m - d.atom φ m * exp (-(l * d.rate φ)) := by
        have := mul_le_mul_of_nonneg_left e2 a0.le; linarith
      have := log_le_log (by positivity) h1
      rwa [log_mul a0.ne' (by positivity), log_div x0.ne' (by positivity), log_mul l0.ne' b0.ne',
        ← add_sub_assoc, ← add_assoc] at this
    have up : log (1 + l * d.rate φ) ≤ |log (1 + l)| + log 2 + max 0 (log (d.rate φ)) := by
      have h1 : 1 + l * d.rate φ ≤ (1 + l) * (2 * max 1 (d.rate φ)) := by
        have m1 := le_max_left 1 (d.rate φ)
        have m2 := le_max_right 1 (d.rate φ)
        nlinarith
      have m0 : 0 < max 1 (d.rate φ) := by positivity
      have := log_le_log (by positivity) h1
      rw [log_mul (by positivity) (by positivity), log_mul (by norm_num) m0.ne'] at this
      have e : log (max 1 (d.rate φ)) = max 0 (log (d.rate φ)) := by
        rcases le_total 1 (d.rate φ) with h | h
        · rw [max_eq_right h, max_eq_right (log_nonneg h)]
        · rw [max_eq_left h, max_eq_left (log_nonpos b0.le h), log_one]
      rw [e] at this
      linarith [le_abs_self (log (1 + l))]
    have hl := neg_abs_le (log l)
    refine ⟨by rw [sub_pos]; exact mul_lt_of_lt_one_right a0 e1, by positivity, fun h => by simp at h, ?_, by linarith⟩
    have : min 0 (log (d.rate φ)) + max 0 (log (d.rate φ)) = log (d.rate φ) := by rw [min_add_max, zero_add]
    linarith

lemma since_eq (φ : κ → ℝ) (g : γ) : since d φ g = ∑ m with d.group m = g, (d.atom φ m - d.enter φ m) := by
  unfold since Late.entries Data.hazard; rw [Finset.sum_sub_distrib]

lemma unit_le_since {φ : κ → ℝ} (hφ : φ ∈ d.region) (m : ι) :
    d.atom φ m - d.enter φ m ≤ since d φ (d.group m) := by
  rw [since_eq]
  exact Finset.single_le_sum (f := fun m => d.atom φ m - d.enter φ m) (fun m _ => (unit_since d hφ m).1.le) (by simp)

lemma since_pos {φ : κ → ℝ} (hφ : φ ∈ d.region) (m : ι) : 0 < since d φ (d.group m) :=
  (unit_since d hφ m).1.trans_le (unit_le_since d hφ m)

lemma entries_nonneg {φ : κ → ℝ} (hφ : φ ∈ d.region) (g : γ) : 0 ≤ d.entries φ g :=
  Finset.sum_nonneg fun m _ => (unit_since d hφ m).2.1

/-- What a failure adds beside its group: `log (b H_f / (H - A))`. -/
noncomputable def term (φ : κ → ℝ) (f : F) : ℝ :=
  log (d.rate φ) + log (d.atom φ (d.at f)) - log (since d φ (d.group (d.at f)))

lemma logShape_eq (φ : κ → ℝ) (f : F) : d.logShape φ f = log (d.rate φ) := by
  unfold Data.logShape Late.rate; rw [d.same f]; cases d.scale <;> simp

lemma term_le {φ : κ → ℝ} (hφ : φ ∈ d.region) (f : F) :
    term d φ f ≤ cost d (d.at f) + max 0 (log (d.rate φ)) ∧ (d.lag (d.at f) = none → term d φ f ≤ log (d.rate φ)) := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := unit_since d hφ (d.at f)
  have h6 := log_le_log h1 (unit_le_since d hφ (d.at f))
  unfold term
  refine ⟨by linarith, fun h => ?_⟩
  rw [h3 h, sub_zero] at h6
  linarith

variable {law : ℝ → Measure ℝ} {m θ' : ℝ → ℝ → ℝ}

/-- What a group adds beside the terms of its failures: `χ` at the hazard `m (H - A)` and the variance `θ'`. -/
noncomputable def rest (law : ℝ → Measure ℝ) (m θ' : ℝ → ℝ → ℝ) (φ : κ → ℝ) (θ : ℝ) (g : γ) : ℝ :=
  chi (law (θ' θ (d.entries φ g))) (d.count g) (m θ (d.entries φ g) * since d φ g)

lemma count_pos (f : F) : 1 ≤ d.count (d.group (d.at f)) :=
  Finset.card_pos.mpr ⟨f, by simp⟩

lemma empty_group {g : γ} (h : ∀ m, d.group m ≠ g) (φ : κ → ℝ) :
    d.count g = 0 ∧ d.hazard φ g = 0 ∧ d.entries φ g = 0 := by
  refine ⟨?_, ?_, ?_⟩
  · unfold Data.count; rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]; exact fun f _ => h _
  · unfold Data.hazard; rw [Finset.filter_eq_empty_iff.mpr fun m _ => h m, Finset.sum_empty]
  · unfold Late.entries; rw [Finset.filter_eq_empty_iff.mpr fun m _ => h m, Finset.sum_empty]

/-- The log-likelihood by Lemma 6. -/
lemma lateLik_eq (hs : Shifts law m θ') {φ : κ → ℝ} (hφ : φ ∈ d.region) {θ : ℝ} (hθ : 0 ≤ θ) :
    d.lateLik φ (law θ) = ∑ f, term d φ f + ∑ g with ∃ i, d.group i = g, rest d law m θ' φ θ g - ∑ f, d.o (d.at f) := by
  classical
  have grp (g : γ) : psi (law θ) (d.count g) (d.hazard φ g) - psi (law θ) 0 (d.entries φ g) =
      (if ∃ i, d.group i = g then rest d law m θ' φ θ g else 0) - d.count g * log (since d φ g) := by
    split_ifs with h
    · obtain ⟨i, rfl⟩ := h
      set g := d.group i
      have A0 := entries_nonneg d hφ g
      have S0 : 0 < since d φ g := since_pos d hφ i
      have hAH : d.entries φ g < d.hazard φ g := by unfold since at S0; linarith
      have M0 := hs.pos θ _ hθ A0
      have F0 := hs.frailty θ hθ
      have F1 := hs.frailty _ (hs.var θ _ hθ A0).1
      have r := hs.ratio θ _ _ hθ A0 hAH (d.count g)
      have p1 := F0.mass_pos (d.count g) (A0.trans_lt hAH)
      have p2 := F0.mass_zero_pos A0
      have p3 := F1.mass_pos (d.count g) (mul_pos M0 S0)
      unfold psi
      rw [← log_div p1.ne' p2.ne', r, log_mul (pow_pos M0 _).ne' (by exact p3.ne'), log_pow, rest, chi, psi,
        log_mul M0.ne' S0.ne']
      unfold since; ring
    · push Not at h
      obtain ⟨e1, e2, e3⟩ := empty_group d h φ
      rw [e1, e2, e3]; simp
  unfold Late.lateLik
  simp only [grp]
  rw [Finset.sum_sub_distrib, ← Finset.sum_filter]
  have e : ∑ g, (d.count g : ℝ) * log (since d φ g) = ∑ f, log (since d φ (d.group (d.at f))) := by
    rw [← Finset.sum_fiberwise Finset.univ (fun f => d.group (d.at f))]
    refine Finset.sum_congr rfl fun g _ => ?_
    rw [Finset.sum_congr rfl fun f hf => by rw [(Finset.mem_filter.mp hf).2], Finset.sum_const, nsmul_eq_mul]; rfl
  rw [e]
  have e2 : d.failures φ = ∑ f, (log (d.rate φ) + log (d.atom φ (d.at f))) - ∑ f, d.o (d.at f) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun f _ => ?_
    rw [logShape_eq, Data.atom, log_exp]; ring
  rw [e2]
  unfold term
  rw [Finset.sum_sub_distrib (s := Finset.univ) (f := fun f => log (d.rate φ) + log (d.atom φ (d.at f)))]
  ring

/-- The log of the length of the parameters. -/
noncomputable def size (φ : κ → ℝ) : ℝ := log (1 + ‖φ‖)

lemma size_nonneg (φ : κ → ℝ) : 0 ≤ size φ := log_nonneg (by linarith [norm_nonneg φ])

lemma rate_le {φ : κ → ℝ} (hφ : φ ∈ d.region) : max 0 (log (d.rate φ)) ≤ size φ := by
  refine max_le (size_nonneg φ) (log_le_log hφ ?_)
  unfold Late.rate; cases d.scale with
  | none => simp only [Option.elim_none]; linarith [norm_nonneg φ]
  | some k => simp only [Option.elim_some]; linarith [(le_abs_self (φ k)).trans (norm_le_pi_norm φ k)]

/-- The log of `1 + 2 Θ A` is at most the largest entry atom and a constant. -/
lemma entries_le {Θ : ℝ} (hΘ : 0 ≤ Θ) : ∃ K, 0 ≤ K ∧ ∀ φ ∈ d.region, ∀ g, ∀ θ ∈ Icc 0 Θ,
    log (1 + 2 * θ * d.entries φ g) ≤ d.alpha g φ + K := by
  set O := ∑ m, exp (d.o m)
  have O0 : 0 ≤ O := Finset.sum_nonneg fun m _ => (exp_pos _).le
  refine ⟨log (1 + 2 * Θ * O), log_nonneg (by have : 0 ≤ 2 * Θ * O := by positivity
                                              linarith), fun φ hφ g θ hθ => ?_⟩
  have α0 := alpha_nonneg d g φ
  have h1 : d.entries φ g ≤ O * exp (d.alpha g φ) := by
    unfold Late.entries
    rw [Finset.sum_mul]
    refine (Finset.sum_le_sum fun m hm => ?_).trans (Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
      fun m _ _ => by positivity)
    have hg : d.group m = g := by simpa using hm
    subst hg
    have h2 := le_alpha d φ m
    unfold Late.entryAtom at h2
    unfold Late.enter
    cases h : d.lag m with
    | none => simp only [Option.elim_none]; positivity
    | some l =>
      simp only [h, Option.elim_some, ite_true] at h2 ⊢
      unfold Data.atom
      rw [← exp_add, ← exp_add]
      refine exp_le_exp.mpr ?_
      have l0 := d.lag_pos m l h
      have : l * d.turn φ ≤ l * d.rate φ := by
        gcongr
        unfold Late.turn Late.rate; cases d.scale <;> simp
      linarith
  have e : log (1 + 2 * Θ * O) + d.alpha g φ = log ((1 + 2 * Θ * O) * exp (d.alpha g φ)) := by
    rw [log_mul (by positivity) (exp_pos _).ne', log_exp]
  rw [add_comm (d.alpha g φ), e]
  have A0 := entries_nonneg d hφ g
  refine log_le_log (by have := hθ.1; positivity) ?_
  have h3 : 1 ≤ exp (d.alpha g φ) := one_le_exp α0
  calc 1 + 2 * θ * d.entries φ g ≤ exp (d.alpha g φ) + 2 * Θ * (O * exp (d.alpha g φ)) := by
        have := hθ.2; have := hθ.1; gcongr
    _ = _ := by ring

/-- The heart of Theorem 20: where the log-likelihood is at least `- M`, at a variance up to `Θ`, the parameters
are bounded and the shape is not near 0. -/
theorem late_bounded (hs : Shifts law m θ') (hn : ∀ v, ¬ d.Escapes v)
    (hstart : ∀ k, d.scale = some k → ∃ f, d.lag (d.at f) = none) {Θ C c : ℝ} (hΘ : 0 ≤ Θ) (hc : 0 < c)
    (ht : ∀ θ ∈ Icc 0 Θ, Tails (law θ) (Fintype.card F) C c) (M : ℝ) :
    ∃ R, ∀ φ ∈ d.region, ∀ θ ∈ Icc 0 Θ, -M ≤ d.lateLik φ (law θ) → ‖φ‖ ≤ R ∧ exp (-R) ≤ d.rate φ := by
  classical
  obtain ⟨η, η0, hη⟩ := defect_grows d hn
  obtain ⟨K₀, K₀0, hK₀⟩ := entries_le d hΘ
  set Q := ∑ i, cost d i with hQ
  have Q0 : 0 ≤ Q := Finset.sum_nonneg fun i _ => cost_nonneg d i
  have hcost (i : ι) : cost d i ≤ Q := Finset.single_le_sum (fun i _ => cost_nonneg d i) (Finset.mem_univ i)
  set O := ∑ i, |d.o i| with hO
  have O0 : 0 ≤ O := Finset.sum_nonneg fun i _ => abs_nonneg _
  have ho (i : ι) : |d.o i| ≤ O := Finset.single_le_sum (f := fun i => |d.o i|) (fun i _ => abs_nonneg _) (Finset.mem_univ i)
  set N : ℝ := ((Fintype.card F : ℕ) : ℝ)
  set G : ℝ := ((Fintype.card γ : ℕ) : ℝ)
  have N0 : 0 ≤ N := Nat.cast_nonneg _
  have G0 : 0 ≤ G := Nat.cast_nonneg _
  -- no term is below `- T s`, with `s = 1 + log (1 + ‖φ‖)`
  obtain ⟨T, hT⟩ : ∃ T, T = |M| + N * O + N * (Q + 1) + G * |C| + |C| := ⟨_, rfl⟩
  have T0 : 0 ≤ T := by rw [hT]; positivity
  have T1 : |C| ≤ T := by
    have : 0 ≤ |M| + N * O + N * (Q + 1) + G * |C| := by positivity
    rw [hT]; linarith
  obtain ⟨E, hE⟩ : ∃ E, E = 2 * T / c + K₀ + Q + 1 + 2 * T + O + O := ⟨_, rfl⟩
  have E0 : 0 ≤ E := by rw [hE]; positivity
  have main : ∀ φ ∈ d.region, ∀ θ ∈ Icc 0 Θ, -M ≤ d.lateLik φ (law θ) →
      -(T * (1 + size φ)) ≤ log (d.rate φ) ∧
      (∀ i, d.y i ⬝ᵥ φ - d.alpha (d.group i) φ ≤ E * (1 + size φ)) ∧
      ∀ f, -(d.y (d.at f) ⬝ᵥ φ) ≤ E * (1 + size φ) ∧
        ∀ i, d.group i = d.group (d.at f) → d.y i ⬝ᵥ φ - d.y (d.at f) ⬝ᵥ φ ≤ E * (1 + size φ) := by
    intro φ hφ θ hθ hM
    have L0 := size_nonneg φ
    set L := size φ
    have bL := rate_le d hφ
    have up (f : F) : term d φ f ≤ Q + L := (term_le d hφ f).1.trans (add_le_add (hcost _) bL)
    have ps (g : γ) := entries_nonneg d hφ g
    have tl (g : γ) := ht _ ⟨(hs.var θ _ hθ.1 (ps g)).1, (hs.var θ _ hθ.1 (ps g)).2.trans hθ.2⟩
    have cl (g : γ) : d.count g ≤ Fintype.card F := by unfold Data.count; exact Finset.card_le_univ _
    have hH (i : ι) : 0 < m θ (d.entries φ (d.group i)) * since d φ (d.group i) :=
      mul_pos (hs.pos θ _ hθ.1 (ps _)) (since_pos d hφ i)
    have rle (g : γ) (hg : ∃ i, d.group i = g) : rest d law m θ' φ θ g ≤ |C| := by
      obtain ⟨i, rfl⟩ := hg
      unfold rest
      rcases Nat.eq_zero_or_pos (d.count (d.group i)) with h | h
      · rw [h]; have := (tl (d.group i)).2 _ (hH i)
        have h2 : 0 ≤ c * max (log (m θ (d.entries φ (d.group i)) * since d φ (d.group i))) 0 := by positivity
        linarith [le_abs_self C]
      · have := (tl (d.group i)).1 _ h (cl _) _ (hH i)
        have h2 : 0 ≤ c * |log (m θ (d.entries φ (d.group i)) * since d φ (d.group i))| := by positivity
        linarith [le_abs_self C]
    rw [lateLik_eq d hs hφ hθ.1] at hM
    have so : -∑ f, d.o (d.at f) ≤ N * O := by
      rw [← Finset.sum_neg_distrib]
      refine (Finset.sum_le_card_nsmul _ _ O fun f _ => (neg_le_abs _).trans (ho _)).trans_eq ?_
      rw [Finset.card_univ, nsmul_eq_mul]
    have sr : ∑ g with ∃ i, d.group i = g, rest d law m θ' φ θ g ≤ G * |C| := by
      refine (Finset.sum_le_card_nsmul _ _ |C| fun g hg => rle g (Finset.mem_filter.mp hg).2).trans ?_
      rw [nsmul_eq_mul]
      have : ((Finset.univ.filter fun g => ∃ i, d.group i = g).card : ℝ) ≤ G := by
        exact Nat.cast_le.mpr (Finset.card_le_univ _)
      gcongr
    have st : ∑ f, term d φ f ≤ N * (Q + L) := by
      refine (Finset.sum_le_card_nsmul _ _ (Q + L) fun f _ => up f).trans_eq ?_
      rw [Finset.card_univ, nsmul_eq_mul]
    have big : |M| + N * O + N * (Q + L) + G * |C| + |C| ≤ T * (1 + L) := by
      have e : T * (1 + L) - (|M| + N * O + N * (Q + L) + G * |C| + |C|) =
          N + (|M| + N * O + N * Q + G * |C| + |C|) * L := by rw [hT]; ring
      have : 0 ≤ N + (|M| + N * O + N * Q + G * |C| + |C|) * L := by positivity
      linarith
    have hMM := le_abs_self M
    have hC0 := abs_nonneg C
    have lowt (f : F) : -(T * (1 + L)) ≤ term d φ f := by
      have h1 : ∑ f' ∈ Finset.univ.erase f, term d φ f' ≤ N * (Q + L) := by
        refine (Finset.sum_le_card_nsmul _ _ (Q + L) fun f _ => up f).trans ?_
        rw [nsmul_eq_mul]
        have : ((Finset.univ.erase f).card : ℝ) ≤ N := by exact Nat.cast_le.mpr (Finset.card_le_univ _)
        gcongr
      have h2 := Finset.add_sum_erase Finset.univ (term d φ) (Finset.mem_univ f)
      linarith
    have lowr (i : ι) : -(T * (1 + L)) ≤ rest d law m θ' φ θ (d.group i) := by
      have hi : d.group i ∈ Finset.univ.filter fun g => ∃ i, d.group i = g := by simp
      have h1 : ∑ g ∈ (Finset.univ.filter fun g => ∃ i, d.group i = g).erase (d.group i), rest d law m θ' φ θ g ≤
          G * |C| := by
        refine (Finset.sum_le_card_nsmul _ _ |C| fun g hg =>
          rle g (Finset.mem_filter.mp (Finset.mem_of_mem_erase hg)).2).trans ?_
        rw [nsmul_eq_mul]
        have : (((Finset.univ.filter fun g => ∃ i, d.group i = g).erase (d.group i)).card : ℝ) ≤ G := by
          exact Nat.cast_le.mpr (Finset.card_le_univ _)
        gcongr
      have h2 := Finset.add_sum_erase _ (rest d law m θ' φ θ) hi
      linarith
    have TL : 0 ≤ T * (1 + L) := by positivity
    have CT : C ≤ T * (1 + L) := (le_abs_self C).trans (T1.trans (by nlinarith))
    -- the shape
    have bl : -(T * (1 + L)) ≤ log (d.rate φ) := by
      cases h : d.scale with
      | none => have : d.rate φ = 1 := by simp [Late.rate, h]
                rw [this, log_one]; linarith
      | some k =>
        obtain ⟨f, hf⟩ := hstart k h
        exact (lowt f).trans ((term_le d hφ f).2 hf)
    -- the hazards after the entries
    have Hu (i : ι) : log (m θ (d.entries φ (d.group i)) * since d φ (d.group i)) ≤ 2 * T / c * (1 + L) := by
      have hr := lowr i
      unfold rest at hr
      have e : 2 * T / c * (1 + L) = (T * (1 + L) + T * (1 + L)) / c := by ring
      rw [e, le_div_iff₀ hc]
      rcases Nat.eq_zero_or_pos (d.count (d.group i)) with h | h
      · rw [h] at hr
        have h1 := (tl (d.group i)).2 _ (hH i)
        have h2 := mul_le_mul_of_nonneg_left (le_max_left (log (m θ (d.entries φ (d.group i)) * since d φ (d.group i))) 0) hc.le
        linarith
      · have h1 := (tl (d.group i)).1 _ h (cl _) _ (hH i)
        have h2 := mul_le_mul_of_nonneg_left (le_abs_self (log (m θ (d.entries φ (d.group i)) * since d φ (d.group i)))) hc.le
        linarith
    have Hl (f : F) : -(2 * T / c * (1 + L)) ≤
        log (m θ (d.entries φ (d.group (d.at f))) * since d φ (d.group (d.at f))) := by
      have hr := lowr (d.at f)
      unfold rest at hr
      have e : 2 * T / c * (1 + L) = (T * (1 + L) + T * (1 + L)) / c := by ring
      rw [e, ← neg_div, div_le_iff₀ hc]
      have h1 := (tl (d.group (d.at f))).1 _ (count_pos d f) (cl _) _ (hH (d.at f))
      have h2 := mul_le_mul_of_nonneg_left (neg_abs_le
        (log (m θ (d.entries φ (d.group (d.at f))) * since d φ (d.group (d.at f))))) hc.le
      linarith
    have ls (i : ι) : log (m θ (d.entries φ (d.group i)) * since d φ (d.group i)) =
        log (m θ (d.entries φ (d.group i))) + log (since d φ (d.group i)) :=
      log_mul (hs.pos θ _ hθ.1 (ps _)).ne' (since_pos d hφ i).ne'
    have atom_log (i : ι) : log (d.atom φ i) = d.y i ⬝ᵥ φ + d.o i := by rw [Data.atom, log_exp]
    -- a unit's hazard is at most its group's, but for the shape
    have unit (i : ι) : d.y i ⬝ᵥ φ + d.o i ≤ log (since d φ (d.group i)) + Q + L - log (d.rate φ) := by
      obtain ⟨h1, -, -, -, h5⟩ := unit_since d hφ i
      have h6 := log_le_log h1 (unit_le_since d hφ i)
      rw [atom_log] at h5
      linarith [hcost i]
    have Tc : 0 ≤ 2 * T / c := by positivity
    have EL : E * (1 + L) = 2 * T / c * (1 + L) + (K₀ + Q + 1 + O + O) * (1 + L) + 2 * (T * (1 + L)) := by rw [hE]; ring
    have EK : K₀ + Q + L + O + O ≤ (K₀ + Q + 1 + O + O) * (1 + L) := by
      have : 0 ≤ (K₀ + Q + O + O) * L := by positivity
      nlinarith
    have oi (i : ι) := abs_le.mp (ho i)
    refine ⟨bl, fun i => ?_, fun f => ⟨?_, fun i hi => ?_⟩⟩
    · have h1 := unit i
      have h2 := Hu i
      rw [ls] at h2
      have h3 := hs.low θ _ hθ.1 (ps (d.group i))
      have h4 := hK₀ φ hφ (d.group i) θ hθ
      linarith [(oi i).1]
    · have h1 := lowt f
      unfold term at h1
      rw [atom_log] at h1
      have h2 := Hl f
      rw [ls] at h2
      have h3 := log_nonpos (hs.pos θ _ hθ.1 (ps (d.group (d.at f)))).le (hs.le_one θ _ hθ.1 (ps _))
      have h4 := (le_max_right 0 (log (d.rate φ))).trans bL
      linarith [(oi (d.at f)).2]
    · have h1 := lowt f
      unfold term at h1
      rw [atom_log] at h1
      have h2 := unit i
      rw [hi] at h2
      have h4 := (le_max_right 0 (log (d.rate φ))).trans bL
      have h5 : 0 ≤ 2 * T / c * (1 + L) := by positivity
      linarith [(oi (d.at f)).2, (oi i).1]
  -- the length
  set U : ℝ := ((Fintype.card ι : ℕ) : ℝ)
  have U0 : 0 ≤ U := Nat.cast_nonneg _
  set V := U * E + N * (E + U * E) with hV
  have V0 : 0 ≤ V := by positivity
  have small : ∀ φ ∈ d.region, ∀ θ ∈ Icc 0 Θ, -M ≤ d.lateLik φ (law θ) → η * ‖φ‖ ≤ V * (1 + size φ) := by
    intro φ hφ θ hθ hM
    obtain ⟨-, h2, h3⟩ := main φ hφ θ hθ hM
    have L0 := size_nonneg φ
    have EL : 0 ≤ E * (1 + size φ) := by positivity
    refine (hη φ).trans ?_
    unfold defect
    have k1 : max (-d.turn φ) 0 = 0 := by
      refine max_eq_right ?_
      have hr : 0 < d.rate φ := hφ
      unfold Late.turn; unfold Late.rate at hr
      cases h : d.scale with
      | none => simp
      | some k => rw [h] at hr; simp only [Option.elim_some] at hr ⊢; linarith
    have k2 : ∑ i, max (d.y i ⬝ᵥ φ - d.alpha (d.group i) φ) 0 ≤ U * (E * (1 + size φ)) := by
      refine (Finset.sum_le_card_nsmul _ _ _ fun i _ => max_le (h2 i) EL).trans_eq ?_
      rw [Finset.card_univ, nsmul_eq_mul]
    have k3 : ∑ f, (max (-(d.y (d.at f) ⬝ᵥ φ)) 0 +
        ∑ i with d.group i = d.group (d.at f), max (d.y i ⬝ᵥ φ - d.y (d.at f) ⬝ᵥ φ) 0) ≤
        N * (E * (1 + size φ) + U * (E * (1 + size φ))) := by
      refine (Finset.sum_le_card_nsmul _ _ (E * (1 + size φ) + U * (E * (1 + size φ))) fun f _ =>
        add_le_add (max_le (h3 f).1 EL) ?_).trans_eq
        (by rw [Finset.card_univ, nsmul_eq_mul])
      refine (Finset.sum_le_card_nsmul _ _ (E * (1 + size φ)) fun i hi =>
        max_le ((h3 f).2 i (Finset.mem_filter.mp hi).2) EL).trans ?_
      rw [nsmul_eq_mul]
      have : ((Finset.univ.filter fun i => d.group i = d.group (d.at f)).card : ℝ) ≤ U := by
        exact Nat.cast_le.mpr (Finset.card_le_univ _)
      gcongr
    calc _ ≤ 0 + U * (E * (1 + size φ)) + N * (E * (1 + size φ) + U * (E * (1 + size φ))) := by
          rw [k1]; gcongr
      _ = _ := by rw [hV]; ring
  -- a line beats a logarithm
  obtain ⟨R, R0, hR⟩ : ∃ R, 0 ≤ R ∧ ∀ x : ℝ, 0 ≤ x → η * x ≤ V * (1 + log (1 + x)) → x ≤ R := by
    refine ⟨(2 * V + η / 2 + V * |log (2 * (V + 1) / η)|) * (2 / η), by positivity, fun x hx h => ?_⟩
    set a := η / (2 * (V + 1))
    have a0 : 0 < a := by positivity
    have h1 : log (1 + x) ≤ a * (1 + x) + |log (2 * (V + 1) / η)| := by
      have h2 := log_le_sub_one_of_pos (show 0 < a * (1 + x) by positivity)
      rw [log_mul a0.ne' (by positivity)] at h2
      have h3 : log (2 * (V + 1) / η) = -log a := by rw [← log_inv]; congr 1; simp only [a]; field_simp
      have := neg_abs_le (log a)
      rw [h3, abs_neg]; linarith
    have h4 : V * (a * (1 + x)) ≤ η / 2 * (1 + x) := by
      have : V * a ≤ η / 2 := by
        simp only [a]; rw [← mul_div_assoc, div_le_div_iff₀ (by positivity) two_pos]; nlinarith
      calc _ = V * a * (1 + x) := by ring
        _ ≤ _ := by gcongr
    have h5 := mul_le_mul_of_nonneg_left h1 V0
    have h6 : η / 2 * x ≤ 2 * V + η / 2 + V * |log (2 * (V + 1) / η)| := by linarith
    calc x = η / 2 * x * (2 / η) := by field_simp
      _ ≤ _ := by gcongr
  refine ⟨max R (T * (1 + log (1 + R))), fun φ hφ θ hθ hM => ?_⟩
  have hx := hR ‖φ‖ (norm_nonneg _) (small φ hφ θ hθ hM)
  refine ⟨hx.trans (le_max_left _ _), ?_⟩
  have h1 := (main φ hφ θ hθ hM).1
  have h2 : size φ ≤ log (1 + R) := log_le_log (by linarith [norm_nonneg φ]) (by linarith)
  have h3 : T * (1 + size φ) ≤ max R (T * (1 + log (1 + R))) := le_trans (by gcongr) (le_max_right _ _)
  rw [← exp_log (show 0 < d.rate φ from hφ)]
  exact exp_le_exp.mpr (by linarith)

/-! ## The likelihood is continuous -/

lemma continuous_atom (i : ι) : Continuous fun φ => d.atom φ i := by
  unfold Data.atom; exact ((continuous_dot _).add continuous_const).rexp

lemma continuous_enter (i : ι) : Continuous fun φ => d.enter φ i := by
  unfold Late.enter; cases d.lag i with
  | none => exact continuous_const
  | some l => exact (continuous_atom d i).mul (continuous_const.mul (continuous_rate d)).neg.rexp

lemma lateLik_continuousOn {K : Set ℝ} (hF : ∀ t ∈ K, IsFrailty (law t))
    (hc : ∀ D H, 0 < H → ContinuousOn (fun t => mass (law t) D H) K) :
    ContinuousOn (fun q : (κ → ℝ) × ℝ => d.lateLik q.1 (law q.2)) (d.region ×ˢ K) := by
  have one (t : ℝ) (ht : t ∈ K) : psi (law t) 0 0 = 0 := by
    have := (hF t ht).prob
    simp [psi, mass]
  unfold Late.lateLik Data.failures
  refine ContinuousOn.add (continuousOn_finsetSum _ fun f _ => ContinuousOn.add ?_ ?_)
    (continuousOn_finsetSum _ fun g _ => ContinuousOn.sub ?_ ?_)
  · exact ((continuous_dot _).comp continuous_fst).continuousOn
  · refine ContinuousOn.congr (f := fun q : (κ → ℝ) × ℝ => log (d.rate q.1)) ?_ fun q _ => logShape_eq d q.1 f
    exact ContinuousOn.log ((continuous_rate d).comp continuous_fst).continuousOn fun q hq => (ne_of_gt hq.1)
  · by_cases hg : ∃ i, d.group i = g
    · obtain ⟨i, rfl⟩ := hg
      have ch : Continuous fun φ => d.hazard φ (d.group i) := by
        unfold Data.hazard; exact continuous_finsetSum _ fun i _ => continuous_atom d i
      have hp (φ) : 0 < d.hazard φ (d.group i) :=
        Finset.sum_pos (fun i _ => atom_pos d φ i) ⟨i, by simp⟩
      refine ContinuousOn.log ?_ fun q hq => ((hF q.2 hq.2).mass_pos _ (hp _)).ne'
      exact (FrailtyExists.mass_continuousOn hF (d.count (d.group i)) (hc _)).comp
        (f := fun q : (κ → ℝ) × ℝ => (q.2, d.hazard q.1 (d.group i)))
        (continuous_snd.prodMk (ch.comp continuous_fst)).continuousOn fun q hq => ⟨hq.2, hp _⟩
    · push Not at hg
      refine (continuousOn_const (c := (0 : ℝ))).congr fun q hq => ?_
      obtain ⟨e1, e2, -⟩ := empty_group d hg q.1
      change psi (law q.2) (d.count g) (d.hazard q.1 g) = 0
      rw [e1, e2]; exact one q.2 hq.2
  · by_cases hg : ∃ i, d.group i = g ∧ d.lag i ≠ none
    · obtain ⟨i, rfl, hi⟩ := hg
      have ch : Continuous fun φ => d.entries φ (d.group i) := by
        unfold Late.entries; exact continuous_finsetSum _ fun i _ => continuous_enter d i
      have hp (φ) : 0 < d.entries φ (d.group i) := by
        have nn (i : ι) : 0 ≤ d.enter φ i := by
          have := atom_pos d φ i
          unfold Late.enter; cases d.lag i with
          | none => simp
          | some l => simp only [Option.elim_some]; positivity
        refine Finset.sum_pos' (fun i _ => nn i) ⟨i, by simp, ?_⟩
        obtain ⟨l, hl⟩ := Option.ne_none_iff_exists'.mp hi
        have := atom_pos d φ i
        unfold Late.enter; rw [hl]; simp only [Option.elim_some]; positivity
      refine ContinuousOn.log ?_ fun q hq => ((hF q.2 hq.2).mass_pos _ (hp _)).ne'
      exact (FrailtyExists.mass_continuousOn hF 0 (hc _)).comp
        (f := fun q : (κ → ℝ) × ℝ => (q.2, d.entries q.1 (d.group i)))
        (continuous_snd.prodMk (ch.comp continuous_fst)).continuousOn fun q hq => ⟨hq.2, hp _⟩
    · push Not at hg
      refine (continuousOn_const (c := (0 : ℝ))).congr fun q hq => ?_
      have : d.entries q.1 g = 0 := by
        unfold Late.entries
        refine Finset.sum_eq_zero fun i hi => ?_
        unfold Late.enter; rw [hg i (by simpa using hi)]; rfl
      change psi (law q.2) 0 (d.entries q.1 g) = 0
      rw [this]; exact one q.2 hq.2

/-! ## Theorem 20 -/

lemma region_nonempty : d.region.Nonempty := by
  classical
  unfold Late.region Late.rate
  cases d.scale with
  | none => exact ⟨0, by simp⟩
  | some k => exact ⟨Pi.single k 1, by simp⟩

/-- Theorem 20 for any family with Lemma 6 and the bounds of Lemma 1. -/
theorem late_best_bounded (hs : Shifts law m θ') (hn : ∀ v, ¬ d.Escapes v)
    (hstart : ∀ k, d.scale = some k → ∃ f, d.lag (d.at f) = none) {Θ C c : ℝ} (hΘ : 0 ≤ Θ) (hc : 0 < c)
    (ht : ∀ θ ∈ Icc 0 Θ, Tails (law θ) (Fintype.card F) C c)
    (hl : ∀ D H, 0 < H → ContinuousOn (fun θ => mass (law θ) D H) (Ici 0)) :
    ∃ φ ∈ d.region, ∃ θ ∈ Icc 0 Θ, ∀ φ' ∈ d.region, ∀ θ' ∈ Icc 0 Θ,
      d.lateLik φ' (law θ') ≤ d.lateLik φ (law θ) := by
  obtain ⟨φ₀, h₀⟩ := region_nonempty d
  have z : (0 : ℝ) ∈ Icc 0 Θ := ⟨le_rfl, hΘ⟩
  obtain ⟨R, hR⟩ := late_bounded d hs hn hstart hΘ hc ht (-(d.lateLik φ₀ (law 0)))
  have cK : IsCompact ({φ : κ → ℝ | ‖φ‖ ≤ R ∧ exp (-R) ≤ d.rate φ} ×ˢ Icc (0 : ℝ) Θ) := by
    refine IsCompact.prod ?_ isCompact_Icc
    refine (isCompact_closedBall (0 : κ → ℝ) R).of_isClosed_subset ?_ fun φ hφ => by simpa using hφ.1
    exact (isClosed_le continuous_norm continuous_const).inter (isClosed_le continuous_const (continuous_rate d))
  obtain ⟨L, hL⟩ : ∃ L : (κ → ℝ) × ℝ → ℝ, ∀ φ θ, d.lateLik φ (law θ) = L (φ, θ) :=
    ⟨fun q => d.lateLik q.1 (law q.2), fun _ _ => rfl⟩
  have cont : ContinuousOn L (d.region ×ˢ Ici 0) :=
    (lateLik_continuousOn d (law := law) (K := Ici 0) (fun t ht => hs.frailty t ht) hl).congr fun q _ =>
      (hL q.1 q.2).symm
  simp only [hL] at *
  have cont' : ContinuousOn L ({φ : κ → ℝ | ‖φ‖ ≤ R ∧ exp (-R) ≤ d.rate φ} ×ˢ Icc (0 : ℝ) Θ) :=
    cont.mono (prod_mono (fun φ hφ => (exp_pos _).trans_le hφ.2) fun θ hθ => hθ.1)
  have mem : ∀ φ ∈ d.region, ∀ θ ∈ Icc 0 Θ, L (φ₀, 0) ≤ L (φ, θ) →
      (φ, θ) ∈ {φ : κ → ℝ | ‖φ‖ ≤ R ∧ exp (-R) ≤ d.rate φ} ×ˢ Icc (0 : ℝ) Θ :=
    fun φ hφ θ hθ h => ⟨hR φ hφ θ hθ (by rwa [neg_neg]), hθ⟩
  have reg : ∀ q ∈ {φ : κ → ℝ | ‖φ‖ ≤ R ∧ exp (-R) ≤ d.rate φ} ×ˢ Icc (0 : ℝ) Θ, q.1 ∈ d.region ∧ q.2 ∈ Icc 0 Θ :=
    fun q hq => ⟨(exp_pos _).trans_le hq.1.2, hq.2⟩
  generalize {φ : κ → ℝ | ‖φ‖ ≤ R ∧ exp (-R) ≤ d.rate φ} ×ˢ Icc (0 : ℝ) Θ = Z at cK cont' mem reg
  obtain ⟨q, hq, hmax⟩ := cK.exists_isMaxOn ⟨(φ₀, 0), mem φ₀ h₀ 0 z le_rfl⟩ cont'
  refine ⟨q.1, (reg q hq).1, q.2, (reg q hq).2, fun φ' h' θ'' h'' => ?_⟩
  by_cases hlow : L (φ₀, 0) ≤ L (φ', θ'')
  · exact hmax (mem φ' h' θ'' h'' hlow)
  · exact (not_le.mp hlow).le.trans (hmax (mem φ₀ h₀ 0 z le_rfl))

/-- **Theorem 20** of `frailty.rst`, the gamma. *(Late entry by groups, a variance in a bounded range.)* If no
direction escapes, and for a Weibull some failure was watched from the start, there is a best answer over each
range `[0, Θ]` of the variance. -/
theorem gamma_late_bounded (hn : ∀ v, ¬ d.Escapes v)
    (hstart : ∀ k, d.scale = some k → ∃ f, d.lag (d.at f) = none) {Θ : ℝ} (hΘ : 0 ≤ Θ) :
    ∃ φ ∈ d.region, ∃ θ ∈ Icc 0 Θ, ∀ φ' ∈ d.region, ∀ θ' ∈ Icc 0 Θ,
      d.lateLik φ' (gammaLaw θ') ≤ d.lateLik φ (gammaLaw θ) := by
  obtain ⟨C, c, hc, h⟩ := FrailtyGamma.gamma_tails Θ (Fintype.card F)
  exact late_best_bounded d gamma_shifts hn hstart hΘ hc h fun D H hH => FrailtyGamma.gamma_continuousOn D hH

/-- **Theorem 20**, the inverse Gaussian. -/
theorem invGauss_late_bounded (hn : ∀ v, ¬ d.Escapes v)
    (hstart : ∀ k, d.scale = some k → ∃ f, d.lag (d.at f) = none) {Θ : ℝ} (hΘ : 0 ≤ Θ) :
    ∃ φ ∈ d.region, ∃ θ ∈ Icc 0 Θ, ∀ φ' ∈ d.region, ∀ θ' ∈ Icc 0 Θ,
      d.lateLik φ' (invGaussLaw θ') ≤ d.lateLik φ (invGaussLaw θ) := by
  obtain ⟨C, c, hc, h⟩ := FrailtyInvGaussBest.invGauss_tails Θ (Fintype.card F)
  exact late_best_bounded d invGauss_shifts hn hstart hΘ hc h fun D H hH => FrailtyInvGaussBest.invGauss_continuousOn D hH

/-! ## Theorem 21 -/

/-- Where no direction gathers the terms of the failures are bounded above together. -/
lemma terms_bounded (hg : ∀ v, ¬ d.Gathers v) : ∃ B, 0 ≤ B ∧ ∀ φ ∈ d.region, ∑ f, term d φ f ≤ B := by
  obtain ⟨B, B0, hB⟩ := FrailtyEnd.gathered_bounded d.toData hg
  set Q := ∑ i, cost d i with hQ
  have Q0 : 0 ≤ Q := Finset.sum_nonneg fun i _ => cost_nonneg d i
  have hcost (i : ι) : cost d i ≤ Q := Finset.single_le_sum (fun i _ => cost_nonneg d i) (Finset.mem_univ i)
  set N : ℝ := ((Fintype.card F : ℕ) : ℝ)
  have N0 : 0 ≤ N := Nat.cast_nonneg _
  refine ⟨B + N * Q, by positivity, fun φ hφ => ?_⟩
  have b0 : 0 < d.rate φ := hφ
  rcases le_total (d.rate φ) 1 with h | h
  · have hl := max_eq_left (log_nonpos b0.le h)
    refine (Finset.sum_le_card_nsmul _ _ Q fun f _ => ?_).trans ?_
    · have := (term_le d hφ f).1
      rw [hl, add_zero] at this
      exact this.trans (hcost _)
    · rw [Finset.card_univ, nsmul_eq_mul]; linarith
  · have hr : φ ∈ d.range := fun k ⟨f, hf⟩ => by
      rw [d.same f] at hf
      have : 0 < d.rate φ := b0
      unfold Late.rate at this; rw [hf] at this; simpa using this
    have lb := log_nonneg h
    have each (f : F) : term d φ f ≤ d.logShape φ f + FrailtyExists.share d.toData φ f + Q := by
      have S0 := since_pos d hφ (d.at f)
      have h1 : d.hazard φ (d.group (d.at f)) ≤ exp Q * since d φ (d.group (d.at f)) := by
        rw [since_eq, Finset.mul_sum]
        refine Finset.sum_le_sum fun i _ => ?_
        obtain ⟨a1, -, -, a4, -⟩ := unit_since d hφ i
        rw [min_eq_left lb, add_zero] at a4
        have : log (d.atom φ i) ≤ Q + log (d.atom φ i - d.enter φ i) := by linarith [hcost i]
        have := exp_le_exp.mpr this
        rwa [exp_add, exp_log (atom_pos d φ i), exp_log a1] at this
      have H0 : 0 < d.hazard φ (d.group (d.at f)) :=
        Finset.sum_pos (fun i _ => atom_pos d φ i) ⟨d.at f, by simp⟩
      have h2 := log_le_log H0 h1
      rw [log_mul (exp_pos _).ne' S0.ne', log_exp] at h2
      unfold term FrailtyExists.share
      rw [logShape_eq, Data.atom, log_exp]; linarith
    refine (Finset.sum_le_sum fun f _ => each f).trans ?_
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    have := hB φ hr
    unfold FrailtyEnd.gathered at this
    linarith

/-- **Theorem 21** of `frailty.rst`. *(The gamma, a variance without end.)* If no direction escapes, for a
Weibull some failure was watched from the start, and no direction is gathering, with the exit atoms, there is a
best answer over all parameters and all variances. -/
theorem gamma_late_best [Nonempty F] (hn : ∀ v, ¬ d.Escapes v)
    (hstart : ∀ k, d.scale = some k → ∃ f, d.lag (d.at f) = none) (hg : ∀ v, ¬ d.Gathers v) :
    ∃ φ ∈ d.region, ∃ θ, 0 ≤ θ ∧ ∀ φ' ∈ d.region, ∀ θ', 0 ≤ θ' →
      d.lateLik φ' (gammaLaw θ') ≤ d.lateLik φ (gammaLaw θ) := by
  classical
  obtain ⟨φ₀, h₀⟩ := region_nonempty d
  obtain ⟨B, -, hB⟩ := terms_bounded d hg
  choose! U hU1 hU2 using FrailtyEnd.gamma_flattens
  set S := ∑ f, d.o (d.at f)
  obtain ⟨f₀⟩ := ‹Nonempty F›
  set g₀ := d.group (d.at f₀)
  have hD0 : 1 ≤ d.count g₀ := count_pos d f₀
  have hall : ∀ᶠ θ in atTop, ∀ g, 1 ≤ d.count g →
      U (d.count g) θ ≤ 0 ∧ ∀ H, 0 < H → chi (gammaLaw θ) (d.count g) H ≤ U (d.count g) θ := by
    refine eventually_all.mpr fun g => ?_
    by_cases h : 1 ≤ d.count g
    · filter_upwards [(hU1 _ h).eventually_le_atBot 0, hU2 _ h] with θ a b _ using ⟨a, b⟩
    · exact Eventually.of_forall fun θ h' => absurd h' h
  obtain ⟨Θ, hΘ⟩ := ((hall.and ((hU1 _ hD0).eventually_lt_atBot
    (d.lateLik φ₀ (gammaLaw 0) - B + S))).and (eventually_ge_atTop 0)).exists_forall_of_atTop
  have far : ∀ θ, max Θ 0 ≤ θ → ∀ φ ∈ d.region, d.lateLik φ (gammaLaw θ) < d.lateLik φ₀ (gammaLaw 0) := by
    intro θ hθ φ hφ
    obtain ⟨⟨h1, h2⟩, h3⟩ := hΘ θ ((le_max_left _ _).trans hθ)
    rw [lateLik_eq d gamma_shifts hφ h3]
    have hH (i : ι) : 0 < 1 / (1 + θ * d.entries φ (d.group i)) * since d φ (d.group i) :=
      mul_pos (gamma_shifts.pos θ _ h3 (entries_nonneg d hφ _)) (since_pos d hφ i)
    have hneg (g : γ) (hx : ∃ i, d.group i = g) :
        rest d gammaLaw (fun θ A => 1 / (1 + θ * A)) (fun θ _ => θ) φ θ g ≤ 0 := by
      obtain ⟨i, rfl⟩ := hx
      unfold rest
      by_cases h : 1 ≤ d.count (d.group i)
      · exact ((h1 _ h).2 _ (hH i)).trans (h1 _ h).1
      · rw [show d.count (d.group i) = 0 by omega]
        exact FrailtyEnd.chi_zero_le (gammaLaw_isFrailty h3) (hH i).le
    have hs : ∑ g with ∃ i, d.group i = g, rest d gammaLaw (fun θ A => 1 / (1 + θ * A)) (fun θ _ => θ) φ θ g ≤
        U (d.count g₀) θ := by
      have hm : g₀ ∈ Finset.univ.filter fun g => ∃ i, d.group i = g := by simp [g₀]
      rw [← Finset.add_sum_erase _ _ hm]
      have a : rest d gammaLaw (fun θ A => 1 / (1 + θ * A)) (fun θ _ => θ) φ θ g₀ ≤ U (d.count g₀) θ :=
        (h1 g₀ hD0).2 _ (hH _)
      have b := Finset.sum_nonpos (s := (Finset.univ.filter fun g => ∃ i, d.group i = g).erase g₀) fun g hg =>
        hneg g (Finset.mem_filter.mp (Finset.mem_of_mem_erase hg)).2
      linarith
    have := hB φ hφ
    linarith
  obtain ⟨φ, hφ, θ, hθ, best⟩ := gamma_late_bounded d hn hstart (Θ := max Θ 0) (le_max_right _ _)
  refine ⟨φ, hφ, θ, hθ.1, fun φ' h' θ'' h'' => ?_⟩
  rcases le_total θ'' (max Θ 0) with h | h
  · exact best φ' h' θ'' ⟨h'', h⟩
  · exact (far θ'' h φ' h').le.trans (best φ₀ h₀ 0 ⟨le_rfl, le_max_right _ _⟩)

#print axioms gamma_late_bounded
#print axioms invGauss_late_bounded
#print axioms gamma_late_best

end Surpyval.FrailtyLateBest
