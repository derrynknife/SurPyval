import SurpyvalProofs.CountsPoissonGeometric
import SurpyvalProofs.CountsMembers
import SurpyvalProofs.CountsEdges

/-!
# Is there a best NegativeBinomial?

**Theorem 3** of `docs/proofs/counts.rst`, for rows without windows.

* `LawEdges G U E`: Lemma 1 for a family of laws of a count: along a part of any sequence of members the parameters tend to a member, or the chance of every count tends to that under a law of `E`; and every law of `E` is such a limit. `law_edges_best_iff` is what Lemma 1 then says. (Theorem 7 uses it too.)
* `negBin_edges`: the edge laws of the NegativeBinomial are the Poissons and the `N_w`.
* (a) `negBin_none_certain`; (b) `negBin_best_iff`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsNegBinExists

open CountsDefinitions CountsOneNumber CountsPoisson CountsLaws CountsMembers CountsEdges CountsPoissonGeometric

variable {rows : List Row} {X : Type*} [TopologicalSpace X]

/-- What Lemma 1 asks for, for the laws `G x` with `x` in `U`. -/
structure LawEdges (G : X → ℕ → ℝ) (U : Set X) (E : Set (ℕ → ℝ)) : Prop where
  cont : ∀ y, ContinuousOn (fun x => G x y) U
  part : ∀ x : ℕ → X, (∀ n, x n ∈ U) → ∃ φ : ℕ → ℕ, StrictMono φ ∧ ((∃ z ∈ U, Tendsto (x ∘ φ) atTop (𝓝 z)) ∨ ∃ g ∈ E, ∀ y, Tendsto (fun n => G (x (φ n)) y) atTop (𝓝 (g y)))
  limit : ∀ g ∈ E, ∃ x : ℕ → X, (∀ n, x n ∈ U) ∧ ∀ y, Tendsto (fun n => G (x n) y) atTop (𝓝 (g y))

/-- **Lemma 1** of counts.rst, for laws of a count: there is a best answer exactly if some member is at least as likely as every edge law. -/
theorem law_edges_best_iff (hr : PlainRows rows) {G : X → ℕ → ℝ} {U : Set X} {E : Set (ℕ → ℝ)} (h : LawEdges G U E) :
    (∃ x, Highest (fun x => lik rows (G x)) U x) ↔ ∃ x ∈ U, ∀ g ∈ E, lik rows g ≤ lik rows (G x) := by
  have hc : ContinuousOn (fun x => ((lik rows (G x) : ℝ) : EReal)) U := by
    refine continuous_coe_real_ereal.comp_continuousOn fun x hx => ?_
    exact lik_tendsto hr fun y => h.cont y x hx
  have he : Edges (fun x => ((lik rows (G x) : ℝ) : EReal)) U ((fun g => ((lik rows g : ℝ) : EReal)) '' E) := by
    constructor
    · intro x hx
      obtain ⟨φ, h1, h2 | ⟨g, hg, h2⟩⟩ := h.part x hx
      · exact ⟨φ, h1, Or.inl h2⟩
      · exact ⟨φ, h1, Or.inr ⟨_, ⟨g, hg, rfl⟩, (continuous_coe_real_ereal.tendsto _).comp (lik_tendsto hr h2)⟩⟩
    · rintro _ ⟨g, hg, rfl⟩
      obtain ⟨x, hx, h2⟩ := h.limit g hg
      exact ⟨x, hx, (continuous_coe_real_ereal.tendsto _).comp (lik_tendsto hr h2)⟩
  have := edges_best_iff hc he
  simp only [EReal.coe_le_coe_iff, forall_mem_image] at this
  exact this

/-! ## The NegativeBinomial by `a = r (1 - p)` and `q = 1 - p` -/

lemma negBin_eq_ratios (r p : ℝ) (y : ℕ) : negBin r p y = p ^ r * ∏ j ∈ Finset.range y, ((r * (1 - p) + (1 - p) * j) / (j + 1)) := by
  unfold negBin; congr 1; refine Finset.prod_congr rfl fun j _ => ?_; ring

lemma mass_le_one {f : ℕ → ℝ} (h : Law f) (y : ℕ) : f y ≤ 1 := by simpa using (h.sum_lt {y}).le

/-- The first mass, where `q → 0` and `a → a₀`. -/
lemma first_mass {r p : ℕ → ℝ} {a₀ : ℝ} (h : ∀ n, (r n, p n) ∈ NegSet) (ha : Tendsto (fun n => r n * (1 - p n)) atTop (𝓝 a₀)) (hq : Tendsto (fun n => 1 - p n) atTop (𝓝 0)) :
    Tendsto (fun n => p n ^ r n) atTop (𝓝 (exp (-a₀))) := by
  have hd : Tendsto (fun x : ℝ => log (1 + x) / x) (𝓝[≠] 0) (𝓝 1) := by
    have h1 : HasDerivAt (fun x : ℝ => log (1 + x)) 1 0 := by simpa using ((hasDerivAt_id (0:ℝ)).const_add 1).log (by simp)
    have h2 := h1.tendsto_slope_zero
    simp only [zero_add, add_zero, log_one, sub_zero, smul_eq_mul] at h2
    exact h2.congr fun x => by ring
  have h3 : Tendsto (fun n => -(1 - p n)) atTop (𝓝[≠] 0) := tendsto_nhdsWithin_iff.2 ⟨by simpa using hq.neg, Eventually.of_forall fun n => by
    have := (h n).2.2; simp only [mem_compl_iff, mem_singleton_iff]; simp only at this; intro h4; linarith⟩
  have h4 := ((ha.neg.mul (hd.comp h3)).rexp)
  rw [mul_one] at h4
  refine h4.congr fun n => ?_
  have h5 := (h n).2.1
  have h6 := (h n).2.2
  simp only at h5 h6
  have h7 : 1 - p n ≠ 0 := by linarith
  simp only [Function.comp]
  rw [rpow_def_of_pos h5, show 1 + -(1 - p n) = p n by ring]
  congr 1; field_simp

/-- The first mass, where `q → 1` and `a → a₀ > 0`. -/
lemma first_mass_gone {r p : ℕ → ℝ} {a₀ : ℝ} (h : ∀ n, (r n, p n) ∈ NegSet) (h0 : 0 < a₀) (ha : Tendsto (fun n => r n * (1 - p n)) atTop (𝓝 a₀)) (hq : Tendsto (fun n => 1 - p n) atTop (𝓝 1)) :
    Tendsto (fun n => p n ^ r n) atTop (𝓝 0) := by
  have hp : Tendsto p atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨by simpa using hq.const_sub 1, Eventually.of_forall fun n => (h n).2.1⟩
  have hr : Tendsto r atTop (𝓝 a₀) := by
    have := ha.div hq one_ne_zero
    rw [div_one] at this
    exact this.congr fun n => mul_div_cancel_right₀ _ (by have := (h n).2.2; simp only at this; linarith)
  refine (tendsto_exp_atBot.comp ((tendsto_log_nhdsGT_zero.comp hp).atBot_mul_pos h0 hr)).congr fun n => ?_
  simp only [Function.comp]
  rw [rpow_def_of_pos (h n).2.1]

lemma prod_poisson (m : ℝ) (y : ℕ) : ∏ j ∈ Finset.range y, ((m + 0 * j) / (j + 1)) = m ^ y / y.factorial := by
  induction y with
  | zero => simp
  | succ y ih =>
    rw [Finset.prod_range_succ, ih, Nat.factorial_succ]
    have : (y.factorial : ℝ) ≠ 0 := by positivity
    have : (y:ℝ) + 1 ≠ 0 := by positivity
    push_cast; field_simp; ring

/-- Where `q → 0` and `a → m`, the NegativeBinomial tends to the Poisson with the mean `m`. -/
lemma to_poisson {r p : ℕ → ℝ} {m : ℝ} (h : ∀ n, (r n, p n) ∈ NegSet) (ha : Tendsto (fun n => r n * (1 - p n)) atTop (𝓝 m)) (hq : Tendsto (fun n => 1 - p n) atTop (𝓝 0)) (y : ℕ) :
    Tendsto (fun n => negBin (r n) (p n) y) atTop (𝓝 (poisson m y)) := by
  simp only [negBin_eq_ratios]
  have h3 := (first_mass h ha hq).mul (tendsto_finsetProd (Finset.range y) fun j _ => ((ha.add (hq.mul_const (j:ℝ))).div_const ((j:ℝ) + 1)))
  rw [prod_poisson, ← mul_div_assoc] at h3
  exact h3

/-- The edge laws of the NegativeBinomial: the Poissons, and the laws `N_w`. -/
def negEdges : Set (ℕ → ℝ) := {g | (∃ m, 0 ≤ m ∧ g = poisson m) ∨ ∃ w ∈ Icc (0:ℝ) 1, g = neverOr w}

lemma negBin_part (x : ℕ → ℝ × ℝ) (hx : ∀ n, x n ∈ NegSet) :
    ∃ φ : ℕ → ℕ, StrictMono φ ∧ ((∃ z ∈ NegSet, Tendsto (x ∘ φ) atTop (𝓝 z)) ∨ ∃ g ∈ negEdges, ∀ y, Tendsto (fun n => negBin (x (φ n)).1 (x (φ n)).2 y) atTop (𝓝 (g y))) := by
  set A : ℕ → ℝ := fun n => (x n).1 * (1 - (x n).2) with hA
  have A0 : ∀ n, 0 < A n := fun n => mul_pos (hx n).1 (sub_pos.2 (hx n).2.2)
  have law := fun n => negBin_law (hx n).1 (hx n).2.1 (hx n).2.2
  have c1 : ∀ n, (x n).2 ^ (x n).1 ∈ Icc (0:ℝ) 1 := fun n => ⟨rpow_nonneg (hx n).2.1.le _, rpow_le_one (hx n).2.1.le (hx n).2.2.le (hx n).1.le⟩
  have q1 : ∀ n, 1 - (x n).2 ∈ Icc (0:ℝ) 1 := fun n => ⟨by linarith [(hx n).2.2], by linarith [(hx n).2.1]⟩
  obtain ⟨⟨a, q, c⟩, φ, hφ, hlim⟩ := CompactSpace.tendsto_subseq (X := ENNReal × Icc (0:ℝ) 1 × Icc (0:ℝ) 1) fun n => (ENNReal.ofReal (A n), ⟨_, q1 n⟩, ⟨_, c1 n⟩)
  have la : Tendsto (fun n => ENNReal.ofReal (A (φ n))) atTop (𝓝 a) := (continuous_fst.tendsto _).comp hlim
  have lq : Tendsto (fun n => 1 - (x (φ n)).2) atTop (𝓝 (q:ℝ)) := ((continuous_subtypeVal.comp (continuous_fst.comp continuous_snd)).tendsto _).comp hlim
  have lc : Tendsto (fun n => (x (φ n)).2 ^ (x (φ n)).1) atTop (𝓝 (c:ℝ)) := ((continuous_subtypeVal.comp (continuous_snd.comp continuous_snd)).tendsto _).comp hlim
  refine ⟨φ, hφ, ?_⟩
  by_cases hat : a = ⊤
  · -- every ratio grows without end, so every mass goes
    right
    refine ⟨neverOr 1, Or.inr ⟨1, by simp, rfl⟩, fun y => ?_⟩
    have hA' : Tendsto (fun n => A (φ n)) atTop atTop := by
      rw [hat] at la
      exact ENNReal.tendsto_ofReal_nhds_top.1 la
    have h1 : Tendsto (fun n => (y + 1) / A (φ n)) atTop (𝓝 0) := tendsto_const_nhds.div_atTop hA'
    have : neverOr 1 y = 0 := by simp [neverOr]
    rw [this]
    refine squeeze_zero (fun n => ((law (φ n)).pos y).le) (fun n => ?_) h1
    have h2 := mass_le_one (law (φ n)) (y + 1)
    have h3 := (law (φ n)).pos y
    have h4 := (hx (φ n)).1
    have h5 := sub_pos.2 (hx (φ n)).2.2
    have h6 := A0 (φ n)
    unfold negBin at h2 h3 ⊢
    rw [Finset.prod_range_succ, ← mul_assoc] at h2
    rw [le_div_iff₀ h6]
    rw [mul_div_assoc', div_le_one (by positivity)] at h2
    refine le_trans ?_ h2
    refine mul_le_mul_of_nonneg_left ?_ h3.le
    simp only [hA]; have : 0 ≤ (y:ℝ) * (1 - (x (φ n)).2) := by positivity
    linarith
  · obtain ⟨a₀, rfl⟩ : ∃ a₀ : NNReal, a = a₀ := ⟨a.toNNReal, (ENNReal.coe_toNNReal hat).symm⟩
    have hA' : Tendsto (fun n => A (φ n)) atTop (𝓝 (a₀:ℝ)) := by
      have := (ENNReal.tendsto_toReal hat).comp la
      exact this.congr fun n => by simp [Function.comp, ENNReal.toReal_ofReal (A0 _).le]
    have lim : ∀ y, Tendsto (fun n => negBin (x (φ n)).1 (x (φ n)).2 y) atTop (𝓝 (c * ∏ j ∈ Finset.range y, (((a₀:ℝ) + q * j) / (j + 1)))) := by
      intro y
      simp only [negBin_eq_ratios]
      exact lc.mul (tendsto_finsetProd _ fun j _ => (hA'.add (lq.mul_const _)).div_const _)
    rcases eq_or_lt_of_le a₀.2 with ha | ha
    · -- `a = 0`
      right
      have ha : (a₀:ℝ) = 0 := ha.symm
      refine ⟨neverOr (1 - c), Or.inr ⟨1 - c, ⟨by linarith [c.2.2], by linarith [c.2.1]⟩, rfl⟩, fun y => ?_⟩
      convert lim y using 2
      cases y with
      | zero => simp [neverOr]
      | succ y => rw [Finset.prod_range_succ']; simp [neverOr, ha]
    have ha : 0 < (a₀:ℝ) := ha
    have mem := fun n => hx (φ n)
    rcases eq_or_lt_of_le q.2.1 with hq | hq
    · -- `q = 0`: the Poisson
      right
      have hq : (q:ℝ) = 0 := hq.symm
      refine ⟨poisson a₀, Or.inl ⟨a₀, ha.le, rfl⟩, fun y => ?_⟩
      rw [hq] at lq
      exact to_poisson (r := fun n => (x (φ n)).1) (p := fun n => (x (φ n)).2) mem hA' lq y
    rcases eq_or_lt_of_le q.2.2 with hq1 | hq1
    · -- `q = 1`: every mass goes
      right
      refine ⟨neverOr 1, Or.inr ⟨1, by simp, rfl⟩, fun y => ?_⟩
      have hq1 : (q:ℝ) = 1 := hq1
      rw [hq1] at lq
      have hc := tendsto_nhds_unique lc (first_mass_gone (r := fun n => (x (φ n)).1) (p := fun n => (x (φ n)).2) mem ha hA' lq)
      convert lim y using 2
      rw [hc]; simp [neverOr]
    · left
      have hq : 0 < (q:ℝ) := hq
      have hq1 : (q:ℝ) < 1 := hq1
      refine ⟨((a₀:ℝ) / q, 1 - q), ⟨by positivity, by simpa using hq1, by simpa using hq⟩, ?_⟩
      refine Tendsto.prodMk_nhds ?_ ?_
      · refine (hA'.div lq hq.ne').congr fun n => mul_div_cancel_right₀ _ (sub_pos.2 (hx (φ n)).2.2).ne'
      · simpa using lq.const_sub 1

lemma along {G : ℝ × ℝ → ℕ → ℝ} {U : Set (ℝ × ℝ)} {g : ℕ → ℝ} {l : Filter ℝ} [l.NeBot] [l.IsCountablyGenerated] {F : ℝ → ℝ × ℝ} (h1 : ∀ᶠ t in l, F t ∈ U) (h2 : ∀ y, Tendsto (fun t => G (F t) y) l (𝓝 (g y))) :
    ∃ x : ℕ → ℝ × ℝ, (∀ n, x n ∈ U) ∧ ∀ y, Tendsto (fun n => G (x n) y) atTop (𝓝 (g y)) := by
  obtain ⟨u, hu⟩ := exists_seq_tendsto l
  obtain ⟨N, hN⟩ := eventually_atTop.1 (hu.eventually h1)
  exact ⟨fun n => F (u (n + N)), fun n => hN _ (by omega), fun y => ((h2 y).comp hu).comp (tendsto_add_atTop_nat N)⟩

lemma negBin_limit : ∀ g ∈ negEdges, ∃ x : ℕ → ℝ × ℝ, (∀ n, x n ∈ NegSet) ∧ ∀ y, Tendsto (fun n => negBin (x n).1 (x n).2 y) atTop (𝓝 (g y)) := by
  have small : ∀ᶠ p in 𝓝[>] (0:ℝ), p ∈ Ioo (0:ℝ) 1 := Ioo_mem_nhdsGT one_pos
  have id' : Tendsto (fun p : ℝ => p) (𝓝[>] 0) (𝓝 0) := tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
  have zero : ∃ x : ℕ → ℝ × ℝ, (∀ n, x n ∈ NegSet) ∧ ∀ y, Tendsto (fun n => negBin (x n).1 (x n).2 y) atTop (𝓝 (neverOr 0 y)) := by
    refine along (G := fun x => negBin x.1 x.2) (F := fun q => (1, 1 - q)) (l := 𝓝[>] 0) (small.mono fun q hq => ⟨one_pos, by simpa using hq.2, by simpa using hq.1⟩) fun y => ?_
    simp only [negBin_one, geometric]
    have := (id'.const_sub 1).mul (((id'.const_sub 1).const_sub 1).pow y)
    convert this using 2
    cases y <;> simp [neverOr]
  rintro g (⟨m, hm, rfl⟩ | ⟨w, ⟨h0, h1⟩, rfl⟩)
  · rcases hm.eq_or_lt with rfl | hm
    · rw [poisson_zero_mean]; exact zero
    · -- `a = m` held, `q → 0`
      have u0 : ∀ n : ℕ, (0:ℝ) < 1 / ((n:ℝ) + 2) := fun n => by positivity
      have u1 : ∀ n : ℕ, 1 / ((n:ℝ) + 2) < 1 := fun n => by
        have : (0:ℝ) ≤ n := Nat.cast_nonneg n
        rw [div_lt_one (by positivity)]; linarith
      have ulim : Tendsto (fun n : ℕ => 1 / ((n:ℝ) + 2)) atTop (𝓝 0) := tendsto_const_nhds.div_atTop (tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop)
      have mem : ∀ n : ℕ, (m / (1 / ((n:ℝ) + 2)), 1 - 1 / ((n:ℝ) + 2)) ∈ NegSet := fun n => ⟨div_pos hm (u0 n), by simpa using u1 n, by simpa using u0 n⟩
      refine ⟨_, mem, fun y => ?_⟩
      have ha : ∀ n : ℕ, m / (1 / ((n:ℝ) + 2)) * (1 - (1 - 1 / ((n:ℝ) + 2))) = m := fun n => by
        rw [sub_sub_cancel, div_mul_cancel₀ _ (u0 n).ne']
      exact to_poisson (r := fun n => m / (1 / ((n:ℝ) + 2))) (p := fun n => 1 - 1 / ((n:ℝ) + 2)) mem (by simp only [ha]; exact tendsto_const_nhds) (by simpa using ulim) y
  · rcases h0.eq_or_lt with rfl | h0
    · exact zero
    rcases h1.eq_or_lt with rfl | h1
    · refine along (G := fun x => negBin x.1 x.2) (F := fun p => (1, p)) (l := 𝓝[>] 0) (small.mono fun p hp => ⟨one_pos, hp.1, hp.2⟩) fun y => ?_
      simp only [negBin_one, geometric]
      have := id'.mul ((id'.const_sub 1).pow y)
      simpa [neverOr] using this
    · obtain ⟨k1, k2⟩ := negBin_to_neverOr h0 h1
      exact along (G := fun x => negBin x.1 x.2) k1 k2

/-- The edge laws of the NegativeBinomial are the Poissons and the `N_w`. -/
theorem negBin_edges : LawEdges (fun x : ℝ × ℝ => negBin x.1 x.2) NegSet negEdges where
  cont y := by
    intro x hx
    unfold negBin
    refine ContinuousAt.continuousWithinAt ?_
    exact (continuousAt_snd.rpow continuousAt_fst (Or.inl hx.2.1.ne')).mul (by fun_prop)
  part := negBin_part
  limit := negBin_limit

/-- **Theorem 3 (a)** of counts.rst. If no row starts late, or no row ends, there is no best NegativeBinomial. -/
theorem negBin_none_certain (hr : PlainRows rows) (hne : rows ≠ []) (h : (∀ r ∈ rows, ¬r.StartsLate) ∨ ∀ r ∈ rows, ¬r.Ends) : ¬∃ x, Highest (fun x : ℝ × ℝ => lik rows (negBin x.1 x.2)) NegSet x := by
  rw [law_edges_best_iff hr negBin_edges]
  rintro ⟨x, hx, hE⟩
  have hx := (negBin_law hx.1 hx.2.1 hx.2.2).lik_lt_one hr hne
  rcases h with h | h
  · have := hE _ (Or.inr ⟨0, by simp, rfl⟩)
    rw [lik_all_zero hr h] at this; linarith
  · have := hE _ (Or.inr ⟨1, by simp, rfl⟩)
    rw [lik_never hr h] at this; linarith

/-- **Theorem 3 (b)** of counts.rst. There is a best NegativeBinomial exactly if some NegativeBinomial is at least as likely as every Poisson and, where no row both starts late and ends, as every law under which a unit fails at its first trial or never. -/
theorem negBin_best_iff (hr : PlainRows rows) :
    (∃ x, Highest (fun x : ℝ × ℝ => lik rows (negBin x.1 x.2)) NegSet x) ↔
      ∃ x ∈ NegSet, (∀ m, 0 ≤ m → lik rows (poisson m) ≤ lik rows (negBin x.1 x.2)) ∧ ((∀ r ∈ rows, r.StartsLate → ¬r.Ends) → ∀ w ∈ Icc (0:ℝ) 1, lik rows (neverOr w) ≤ lik rows (negBin x.1 x.2)) := by
  rw [law_edges_best_iff hr negBin_edges]
  refine exists_congr fun x => and_congr_right fun hx => ⟨fun h => ⟨fun m hm => h _ (Or.inl ⟨m, hm, rfl⟩), fun _ w hw => h _ (Or.inr ⟨w, hw, rfl⟩)⟩, ?_⟩
  rintro ⟨h1, h2⟩ g (⟨m, hm, rfl⟩ | ⟨w, hw, rfl⟩)
  · exact h1 m hm
  · by_cases hb : ∀ r ∈ rows, r.StartsLate → ¬r.Ends
    · exact h2 hb w hw
    · push Not at hb
      obtain ⟨r, m, a, b⟩ := hb
      rw [lik_zero_of_both hr m a b]
      exact ((negBin_law hx.1 hx.2.1 hx.2.2).lik_pos hr.legal).le

end Surpyval.CountsNegBinExists

#print axioms Surpyval.CountsNegBinExists.law_edges_best_iff
#print axioms Surpyval.CountsNegBinExists.negBin_edges
#print axioms Surpyval.CountsNegBinExists.negBin_none_certain
#print axioms Surpyval.CountsNegBinExists.negBin_best_iff
