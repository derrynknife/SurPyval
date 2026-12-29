import SurpyvalProofs.OffsetsMixturesHeld
import SurpyvalProofs.OffsetsMixturesTwoParts

/-!
# How many peaks a mixture of two laws with a place and a scale can have

Theorem 15 of `docs/proofs/offsets_mixtures.rst`: `K` close pairs of failures, at `j - δ` and `j + δ` for `j = 0, ..., K - 1`. For
a small `δ` there is a peak for each pair, at which the second part explains that pair and the first part all the others.

`z = b y - a` is that of "Proofs That a Fit Has a Solution", whose Theorems 1 and 2 are used through `FirstPageExists`.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesPairs

open FirstPageRows OffsetsMixturesTwoParts

variable (L : FirstPageLaw.Law)

/-! ## One law on several exact times -/

/-- The log-likelihood of one failure at each of the times `y`, twice each with `m = 2`. -/
noncomputable def times {ι : Type*} [Fintype ι] (y : ι → ℝ) (q : ℝ × ℝ) : ℝ := ∑ i, log (q.2 * L.φ (q.2 * y i - q.1))

lemma density_pos {q : ℝ × ℝ} (hq : q ∈ half) (y : ℝ) : 0 < q.2 * L.φ (q.2 * y - q.1) := mul_pos hq (L.φ_pos _)

/-- On two different times or more there is one highest point (Theorems 1 and 2 of the first page). -/
lemma times_best {ι : Type*} [Fintype ι] {y : ι → ℝ} (hy : ∃ i j, y i ≠ y j) :
    ∃ q₀ ∈ half, ∀ q ∈ half, q ≠ q₀ → times L y q < times L y q₀ := by
  let rows : List TimeRow := (Finset.univ : Finset ι).toList.map fun i => ⟨.at (y i), 1⟩
  have e : ∀ q ∈ half, times L y q = ell L rows q := by
    intro q hq
    have hq : 0 < q.2 := hq
    simp only [ell, rows, List.map_map, times]
    rw [Finset.sum_map_toList]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Function.comp, TimeRow.value, one_mul]
    rw [log_mul hq.ne' (L.φ_pos _).ne', FirstPageLaw.Law.φ, log_exp]
  have hl : ∀ row ∈ rows, row.Legal := by
    intro row h
    obtain ⟨i, -, rfl⟩ := List.mem_map.mp h
    exact ⟨one_pos, trivial⟩
  have mem (i : ι) : (⟨.at (y i), 1⟩ : TimeRow) ∈ rows := List.mem_map.mpr ⟨i, by simp, rfl⟩
  obtain ⟨i, j, hij⟩ := hy
  obtain ⟨q₀, ⟨h1, h2⟩, h3⟩ := (FirstPageExists.first_one_best_iff (L := L) hl ⟨_, mem i, trivial⟩).mpr fun ⟨t, ht⟩ =>
    hij ((ht _ (mem i) : y i = t).trans (ht _ (mem j) : y j = t).symm)
  refine ⟨q₀, h1, fun q hq hne => ?_⟩
  rw [e q hq, e q₀ h1]
  exact lt_of_le_of_ne (h2 q hq) fun he => hne (h3 q ⟨hq, fun q' hq' => he ▸ h2 q' hq'⟩)

/-! ## Far from a narrow part -/

lemma tail_zero {X : Type*} {l : Filter X} {Z : X → ℝ} (hZ : Tendsto (fun x => |Z x|) l atTop) :
    Tendsto (fun x => L.φ (Z x)) l (𝓝 0) ∧ Tendsto (fun x => Z x * L.φ (Z x)) l (𝓝 0) := by
  obtain ⟨A, B, hA, hB, h⟩ := L.density_tails
  have h1 : Tendsto (fun x => A * exp (-B * |Z x|)) l (𝓝 0) := by
    have := (tendsto_exp_atBot.comp (hZ.const_mul_atTop_of_neg (neg_neg_of_pos hB))).const_mul A
    rwa [mul_zero] at this
  have h2 : Tendsto (fun x => A * (|Z x| * exp (-B * |Z x|))) l (𝓝 0) := by
    have h3 : Tendsto (fun t : ℝ => t * exp (-B * t)) atTop (𝓝 0) := by
      simpa using tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero 1 B hB
    have := (h3.comp hZ).const_mul A
    rwa [mul_zero] at this
  refine ⟨squeeze_zero (fun x => (L.φ_pos _).le) (fun x => h _) h1, squeeze_zero_norm (fun x => ?_) h2⟩
  rw [Real.norm_eq_abs, abs_mul, abs_of_pos (L.φ_pos _)]
  have := mul_le_mul_of_nonneg_left (h (Z x)) (abs_nonneg (Z x)); linarith

/-- The density of a part of the scale `δ / b` at the distance `D ≠ 0` goes to 0. -/
lemma narrow_zero {D : ℝ} (hD : D ≠ 0) (s : ℝ) {q : ℝ × ℝ} (hq : q ∈ half) :
    Tendsto (fun z : ℝ × (ℝ × ℝ) => z.2.2 / z.1 * L.φ (z.2.2 * ((D + s * z.1) / z.1) - z.2.1)) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 0) := by
  have tb : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.2.2) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 q.2) := (continuous_snd.tendsto q).comp tendsto_snd
  have ta : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.2.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 q.1) := (continuous_fst.tendsto q).comp tendsto_snd
  have hr : ∀ᶠ z : ℝ × (ℝ × ℝ) in 𝓝[>] 0 ×ˢ 𝓝 q, 0 < z.1 :=
    tendsto_fst.eventually (self_mem_nhdsWithin : ∀ᶠ r : ℝ in 𝓝[>] 0, r ∈ Ioi (0 : ℝ))
  have hinv : Tendsto (fun z : ℝ × (ℝ × ℝ) => (z.1)⁻¹) (𝓝[>] 0 ×ˢ 𝓝 q) atTop := tendsto_inv_nhdsGT_zero.comp tendsto_fst
  have hq : 0 < q.2 := hq
  set Z : ℝ × (ℝ × ℝ) → ℝ := fun z => z.2.2 * ((D + s * z.1) / z.1) - z.2.1 with hZ
  have hc : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.2.2 * s - z.2.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 (q.2 * s - q.1)) := (tb.mul_const s).sub ta
  have hbig : Tendsto (fun z => |Z z|) (𝓝[>] 0 ×ˢ 𝓝 q) atTop := by
    have h1 : Tendsto (fun z : ℝ × (ℝ × ℝ) => |D| * (z.2.2 * (z.1)⁻¹) - |z.2.2 * s - z.2.1|) (𝓝[>] 0 ×ˢ 𝓝 q) atTop := by
      have := ((tb.pos_mul_atTop hq hinv).const_mul_atTop (abs_pos.mpr hD)).atTop_add hc.abs.neg
      exact this.congr fun z => by ring
    refine tendsto_atTop_mono' _ ?_ h1
    have hb0 : ∀ᶠ z : ℝ × (ℝ × ℝ) in 𝓝[>] 0 ×ˢ 𝓝 q, 0 < z.2.2 := tb.eventually (lt_mem_nhds hq)
    filter_upwards [hr, hb0] with z hz hb
    have e : Z z = D * (z.2.2 * (z.1)⁻¹) + (z.2.2 * s - z.2.1) := by simp only [hZ]; field_simp; ring
    have e2 : |D| * (z.2.2 * (z.1)⁻¹) = |D * (z.2.2 * (z.1)⁻¹)| := by rw [abs_mul, abs_of_pos (mul_pos hb (inv_pos.mpr hz))]
    rw [e, e2]
    have := abs_sub_abs_le_abs_sub (D * (z.2.2 * (z.1)⁻¹)) (-(z.2.2 * s - z.2.1))
    rw [abs_neg, sub_neg_eq_add] at this; exact this
  obtain ⟨h1, h2⟩ := tail_zero L hbig
  have h3 := (h2.sub (hc.mul h1)).const_mul (1 / D)
  rw [mul_zero, sub_zero, mul_zero] at h3
  refine h3.congr' ?_
  filter_upwards [hr] with z hz
  have e : z.2.2 / z.1 = 1 / D * (Z z - (z.2.2 * s - z.2.1)) := by simp only [hZ]; field_simp; ring
  rw [e]; ring

/-! ## The pairs -/

/-- The weight of the second part, its `(a, b)` in units of `δ` from the pair, and the `(a, b)` of the first part. -/
abbrev Q := ℝ × (ℝ × ℝ) × (ℝ × ℝ)

/-- The weight inside `(0, 1)`, and both `b` above 0. -/
def room : Set Q := {q | q.1 ∈ Ioo (0 : ℝ) 1 ∧ q.2.1 ∈ half ∧ q.2.2 ∈ half}

lemma isOpen_room : IsOpen room := (isOpen_Ioo.preimage continuous_fst).inter
  ((isOpen_half.preimage continuous_snd.fst).inter (isOpen_half.preimage continuous_snd.snd))

/-- `-1` or `1`. -/
def side : Bool → ℝ
  | false => -1
  | true => 1

/-- The log-likelihood of the `K` pairs, plus `2 log δ`. -/
noncomputable def pairs (K : ℕ) (j : Fin K) (δ : ℝ) (q : Q) : ℝ :=
  ∑ k : Fin K × Bool, (log ((1 - q.1) * (q.2.2.2 * L.φ (q.2.2.2 * (((k.1 : ℕ) : ℝ) + side k.2 * δ) - q.2.2.1)) +
    q.1 * (q.2.1.2 / δ * L.φ (q.2.1.2 * (((((k.1 : ℕ) : ℝ) - ((j : ℕ) : ℝ)) + side k.2 * δ) / δ) - q.2.1.1))) + if k.1 = j then log δ else 0)

/-- Its limit. -/
noncomputable def apart (K : ℕ) (j : Fin K) (q : Q) : ℝ :=
  ∑ k : Fin K × Bool, if k.1 = j then log (q.1 * (q.2.1.2 * L.φ (q.2.1.2 * side k.2 - q.2.1.1)))
    else log ((1 - q.1) * (q.2.2.2 * L.φ (q.2.2.2 * ((k.1 : ℕ) : ℝ) - q.2.2.1)))

lemma pairs_lim {K : ℕ} (j : Fin K) {q : Q} (hq : q ∈ room) :
    Tendsto (fun z : ℝ × Q => pairs L K j z.1 z.2) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 (apart L K j q)) := by
  obtain ⟨⟨w0, w1⟩, h2, h1⟩ := hq
  have w1 : 0 < 1 - q.1 := sub_pos.mpr w1
  have hr : ∀ᶠ z : ℝ × Q in 𝓝[>] 0 ×ˢ 𝓝 q, 0 < z.1 :=
    tendsto_fst.eventually (self_mem_nhdsWithin : ∀ᶠ r : ℝ in 𝓝[>] 0, r ∈ Ioi (0 : ℝ))
  have tw : Tendsto (fun z : ℝ × Q => z.2.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 q.1) := (continuous_fst.tendsto q).comp tendsto_snd
  have t2 : Tendsto (fun z : ℝ × Q => z.2.2.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 q.2.1) := (continuous_snd.fst.tendsto q).comp tendsto_snd
  have t1 : Tendsto (fun z : ℝ × Q => z.2.2.2) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 q.2.2) := (continuous_snd.snd.tendsto q).comp tendsto_snd
  have td : Tendsto (fun z : ℝ × Q => z.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 0) := tendsto_fst.mono_right nhdsWithin_le_nhds
  -- the first part's density at a time that moves to `y`
  have first (y s : ℝ) : Tendsto (fun z : ℝ × Q => z.2.2.2.2 * L.φ (z.2.2.2.2 * (y + s * z.1) - z.2.2.2.1)) (𝓝[>] 0 ×ˢ 𝓝 q)
      (𝓝 (q.2.2.2 * L.φ (q.2.2.2 * y - q.2.2.1))) := by
    have tb := (continuous_snd.tendsto q.2.2).comp t1
    have ta := (continuous_fst.tendsto q.2.2).comp t1
    have ty : Tendsto (fun z : ℝ × Q => y + s * z.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 y) := by
      have := (td.const_mul s).const_add y; rwa [mul_zero, add_zero] at this
    exact tb.mul ((L.continuous_φ.tendsto _).comp ((tb.mul ty).sub ta))
  refine tendsto_finsetSum _ fun k _ => ?_
  by_cases hk : k.1 = j
  · -- the pair of the second part
    simp only [hk, ite_true, sub_self, zero_add]
    have tb := (continuous_snd.tendsto q.2.1).comp t2
    have ta := (continuous_fst.tendsto q.2.1).comp t2
    have h3 := (((td.mul (tw.const_sub 1)).mul (first ((j : ℕ) : ℝ) (side k.2)))).add
      (tw.mul (tb.mul ((L.continuous_φ.tendsto _).comp ((tb.mul_const (side k.2)).sub ta))))
    rw [zero_mul, zero_mul, zero_add] at h3
    refine (h3.log (mul_pos w0 (density_pos L h2 _)).ne').congr' ?_
    have near : ∀ᶠ z : ℝ × Q in 𝓝[>] 0 ×ˢ 𝓝 q, z.2 ∈ room := tendsto_snd.eventually (isOpen_room.mem_nhds ⟨⟨w0, sub_pos.mp w1⟩, h2, h1⟩)
    filter_upwards [hr, near] with z hz ⟨⟨v0, v1⟩, g2, g1⟩
    have v1 : 0 < 1 - z.2.1 := sub_pos.mpr v1
    have g2' : 0 < z.2.2.1.2 := g2
    have e : side k.2 * z.1 / z.1 = side k.2 := by field_simp
    have p1 := mul_pos v1 (density_pos L g1 (((j : ℕ) : ℝ) + side k.2 * z.1))
    have p2 := mul_pos v0 (mul_pos (div_pos g2' hz) (L.φ_pos (z.2.2.1.2 * side k.2 - z.2.2.1.1)))
    rw [e, ← log_mul (add_pos p1 p2).ne' hz.ne']
    congr 1
    simp only [Function.comp]; field_simp
  · -- another pair: the second part is far away
    simp only [hk, ite_false, add_zero]
    have hD : ((k.1 : ℕ) : ℝ) - ((j : ℕ) : ℝ) ≠ 0 := by
      rw [sub_ne_zero]; exact fun h => hk (Fin.ext (Nat.cast_injective h))
    have far := (narrow_zero L hD (side k.2) h2).comp (tendsto_fst.prodMk t2)
    have h3 := ((tw.const_sub 1).mul (first ((k.1 : ℕ) : ℝ) (side k.2))).add (tw.mul far)
    rw [mul_zero, add_zero] at h3
    exact h3.log (mul_pos w1 (density_pos L h1 _)).ne'

lemma pair_is {K : ℕ} (j : Fin K) : Finset.univ.filter (fun k : Fin K × Bool => k.1 = j) = {j} ×ˢ Finset.univ := by
  ext ⟨a, b⟩; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_product, Finset.mem_singleton, and_true]

lemma sum_pair {K : ℕ} (j : Fin K) (f : Bool → ℝ) : ∑ k ∈ Finset.univ.filter (fun k : Fin K × Bool => k.1 = j), f k.2 = ∑ b, f b := by
  rw [pair_is, Finset.sum_product, Finset.sum_singleton]

lemma sum_rest {K : ℕ} (j : Fin K) (f : Fin K × Bool → ℝ) :
    ∑ k ∈ Finset.univ.filter (fun k : Fin K × Bool => ¬k.1 = j), f k = ∑ k : {k : Fin K × Bool // k.1 ≠ j}, f k.1 :=
  Finset.sum_subtype _ (fun k => by simp) f

lemma apart_eq {K : ℕ} (j : Fin K) {q : Q} (hq : q ∈ room) : apart L K j q =
    2 * log q.1 + (2 * K - 2) * log (1 - q.1) + times L side q.2.1 +
      times L (fun k : {k : Fin K × Bool // k.1 ≠ j} => ((k.1.1 : ℕ) : ℝ)) q.2.2 := by
  obtain ⟨⟨w0, w1⟩, h2, h1⟩ := hq
  have w1 : 0 < 1 - q.1 := sub_pos.mpr w1
  have e1 : ∀ k ∈ Finset.univ.filter (fun k : Fin K × Bool => k.1 = j),
      (if k.1 = j then log (q.1 * (q.2.1.2 * L.φ (q.2.1.2 * side k.2 - q.2.1.1)))
        else log ((1 - q.1) * (q.2.2.2 * L.φ (q.2.2.2 * ((k.1 : ℕ) : ℝ) - q.2.2.1)))) =
        log q.1 + log (q.2.1.2 * L.φ (q.2.1.2 * side k.2 - q.2.1.1)) := fun k hk => by
    rw [ite_eq_left (Finset.mem_filter.mp hk).2, log_mul w0.ne' (density_pos L h2 _).ne']
  have e2 : ∀ k ∈ Finset.univ.filter (fun k : Fin K × Bool => ¬k.1 = j),
      (if k.1 = j then log (q.1 * (q.2.1.2 * L.φ (q.2.1.2 * side k.2 - q.2.1.1)))
        else log ((1 - q.1) * (q.2.2.2 * L.φ (q.2.2.2 * ((k.1 : ℕ) : ℝ) - q.2.2.1)))) =
        log (1 - q.1) + log (q.2.2.2 * L.φ (q.2.2.2 * ((k.1 : ℕ) : ℝ) - q.2.2.1)) := fun k hk => by
    rw [ite_eq_right (Finset.mem_filter.mp hk).2, log_mul w1.ne' (density_pos L h1 _).ne']
  have c1 : (Finset.univ.filter fun k : Fin K × Bool => k.1 = j).card = 2 := by rw [pair_is]; simp
  have c2 : ((Finset.univ.filter fun k : Fin K × Bool => ¬k.1 = j).card : ℝ) = 2 * K - 2 := by
    have := Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset (Fin K × Bool))) (fun k => k.1 = j)
    rw [c1, Finset.card_univ, Fintype.card_prod, Fintype.card_fin, Fintype.card_bool] at this
    have : ((2 : ℕ) : ℝ) + ((Finset.univ.filter fun k : Fin K × Bool => ¬k.1 = j).card : ℝ) = ((K * 2 : ℕ) : ℝ) := by exact_mod_cast this
    push_cast at this; linarith
  rw [apart, ← Finset.sum_filter_add_sum_filter_not _ fun k : Fin K × Bool => k.1 = j, Finset.sum_congr rfl e1, Finset.sum_congr rfl e2,
    Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_const, Finset.sum_const, c1, nsmul_eq_mul, nsmul_eq_mul, c2]
  have s1 := sum_pair j fun b => log (q.2.1.2 * L.φ (q.2.1.2 * side b - q.2.1.1))
  have s2 := sum_rest j fun k => log (q.2.2.2 * L.φ (q.2.2.2 * ((k.1 : ℕ) : ℝ) - q.2.2.1))
  rw [s1, s2]; unfold times; push_cast; ring

/-- The limit has one highest point. -/
lemma apart_top {K : ℕ} (hK : 3 ≤ K) (j : Fin K) : ∃ q₀ ∈ room, ∀ q ∈ room, q ≠ q₀ → apart L K j q < apart L K j q₀ := by
  obtain ⟨p₂, hp₂, t2⟩ := times_best L (y := side) ⟨false, true, by norm_num [side]⟩
  -- two other pairs
  obtain ⟨a, b, ha, hb, hab⟩ : ∃ a b : Fin K, a ≠ j ∧ b ≠ j ∧ a ≠ b := by
    have : 2 ≤ (Finset.univ.erase j).card := by rw [Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_univ, Fintype.card_fin]; omega
    obtain ⟨a, ha, b, hb, hab⟩ := Finset.one_lt_card.mp this
    exact ⟨a, b, Finset.ne_of_mem_erase ha, Finset.ne_of_mem_erase hb, hab⟩
  obtain ⟨p₁, hp₁, t1⟩ := times_best L (y := fun k : {k : Fin K × Bool // k.1 ≠ j} => ((k.1.1 : ℕ) : ℝ))
    ⟨⟨(a, true), ha⟩, ⟨(b, true), hb⟩, fun h => hab (Fin.ext (Nat.cast_injective h))⟩
  have hK' : (3 : ℝ) ≤ K := by exact_mod_cast hK
  have n0 : (0 : ℝ) < 2 * K - 2 := by linarith
  have hw : (2 : ℝ) / (2 + (2 * K - 2)) ∈ Ioo (0 : ℝ) 1 := ⟨by positivity, by rw [div_lt_one (by linarith)]; linarith⟩
  refine ⟨(2 / (2 + (2 * K - 2)), p₂, p₁), ⟨hw, hp₂, hp₁⟩, fun q hq hne => ?_⟩
  rw [apart_eq L j hq, apart_eq L j ⟨hw, hp₂, hp₁⟩]
  obtain ⟨b1, c1⟩ := weight_top (a := 2) (b := 2 * K - 2) two_pos n0 hq.1.1 hq.1.2
  have b2 : times L side q.2.1 ≤ times L side p₂ := by
    by_cases h : q.2.1 = p₂
    · rw [h]
    · exact (t2 _ hq.2.1 h).le
  have b3 : times L (fun k : {k : Fin K × Bool // k.1 ≠ j} => ((k.1.1 : ℕ) : ℝ)) q.2.2 ≤ times L (fun k : {k : Fin K × Bool // k.1 ≠ j} => ((k.1.1 : ℕ) : ℝ)) p₁ := by
    by_cases h : q.2.2 = p₁
    · rw [h]
    · exact (t1 _ hq.2.2 h).le
  simp only
  by_cases n1 : q.1 = 2 / (2 + (2 * K - 2))
  · by_cases n2 : q.2.1 = p₂
    · have n3 : q.2.2 ≠ p₁ := fun n3 => hne (Prod.ext n1 (Prod.ext n2 n3))
      have := t1 _ hq.2.2 n3; linarith
    · have := t2 _ hq.2.1 n2; linarith
  · have := c1 n1; linarith

end Surpyval.OffsetsMixturesPairs
