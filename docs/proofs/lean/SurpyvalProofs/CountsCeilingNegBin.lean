import SurpyvalProofs.CountsThetaBend
import SurpyvalProofs.CountsNearZero

/-!
# The proof that a NegativeBinomial in hand is the best

**Theorem 15a** of `docs/proofs/counts.rst`: `negBin_verified`. The likelihood of a member in hand has the log `l₀`.

* `ThetaRange`: a range of `θ = 1 / r` within `[0, 1]`, limits `m₀`, `m₁` that hold every best mean in it, a `K` that is at least the page's (`thetaBend`) and at least 0, and the ceiling of Theorem 15 at most `l₀ + δ`. `SizeRange`: the same in `r`, with `sizeBend`.
* `best_mean_between`: the page's limits hold every best mean: `∑ n s / N`, and `∑ n e / ∑ n` over the rows that end, with `e` the last count known.
-/

open Real Set Filter Topology

namespace Surpyval.CountsCeilingNegBin

open CountsDefinitions CountsOneNumber CountsPoisson CountsLaws CountsMembers CountsPoissonGeometric CountsNegBinExists CountsChord CountsSoft CountsThetaBend CountsNearZero

variable {rows : List Row} {m θ : ℝ}

/-! ## The best mean at a given `θ` -/

/-- `soft` in `log m` is a family as in `CountsOneNumber.lean`, moved by a constant. -/
lemma soft_climber (h0 : 0 ≤ θ) : ∃ F : ℝ → ℕ → ℝ, Climber F ∧ ∃ c, ∀ t, soft (exp t) θ = F (t + c) := by
  rcases h0.eq_or_lt with rfl | h0
  · exact ⟨_, poisson_climber, 0, fun t => by rw [add_zero, soft_poisson (exp_pos t)]⟩
  · refine ⟨_, negBin_climber (one_div_pos.2 h0), log θ, fun t => ?_⟩
    rw [soft_negBin (exp_pos t) h0]
    show _ = negBin (1 / θ) (1 + exp (t + log θ))⁻¹
    rw [exp_add, exp_log h0, one_div (1 + _)]

/-- `m` is a best mean at `θ`. -/
def BestMean (rows : List Row) (θ m : ℝ) : Prop := 0 < m ∧ ∀ m', 0 < m' → logLik rows (soft m' θ) ≤ logLik rows (soft m θ)

lemma exists_best_mean (hr : PlainRows rows) (he : EndsAndStarts rows) (h0 : 0 ≤ θ) : ∃ m, BestMean rows θ m := by
  obtain ⟨F, hF, c, e⟩ := soft_climber h0
  obtain ⟨t₀, h1, -⟩ := climber_one_best hF hr he
  refine ⟨exp (t₀ - c), exp_pos _, fun m' hm' => ?_⟩
  have h2 := h1.2 (log m' + c) (mem_univ _)
  simp only [← e, exp_log hm'] at h2
  rwa [e, sub_add_cancel]

/-- The last count known of a row. -/
def lastKnown (r : Row) : ℕ := if r.b = ⊤ then r.s else r.b.toNat

/-- The page's upper limit of the best mean. -/
noncomputable def highMean (rows : List Row) : ℝ := (rows.map fun r => r.n * lastKnown r).sum / (rows.map fun r => if r.b = ⊤ then 0 else r.n).sum

lemma soft_step (hm : 0 < m) (h0 : 0 ≤ θ) (y : ℕ) : y * soft m θ y - (y + 1) * soft m θ (y + 1) = (1 + m * θ)⁻¹ * (soft m θ y * (y - m)) := by
  have := soft_ratio hm h0 y
  have a : 0 < 1 + m * θ := by positivity
  field_simp; linear_combination (-1 : ℝ) * this

lemma telescoped (f : ℕ → ℝ) {s b : ℕ} (h : s ≤ b) : ∑ y ∈ Finset.Icc s b, (y * f y - (y + 1) * f (y + 1)) = s * f s - (b + 1) * f (b + 1) := by
  induction b, h using Nat.le_induction with
  | base => simp
  | succ b h ih =>
    have e : Finset.Icc s (b + 1) = insert (b + 1) (Finset.Icc s b) := by ext; simp; omega
    rw [e, Finset.sum_insert (by simp), ih]; push_cast; ring

/-- The mean count of a row, given what is known of it, is at least its first count and at most its last, or `m` more for a unit still running: as limits of the slope of the log of its chance. -/
lemma row_slope {F : ℝ → ℕ → ℝ} (hF : Climber F) {t : ℝ} (hm : 0 < m) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) (e : F t = soft m θ) {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) (hb : 1 ≤ s ∨ b < ⊤) :
    (1 + m * θ)⁻¹ * (s - m) ≤ logSlope F s b t ∧ logSlope F s b t ≤ (1 + m * θ)⁻¹ * (if b = ⊤ then (s:ℝ) else b.toNat - m) := by
  have law := soft_law hm h0
  have a : 0 < 1 + m * θ := by positivity
  have a' : 0 < (1 + m * θ)⁻¹ := inv_pos.2 a
  have ch := chance_pos hF hsb t
  have fin : ∀ b, s ≤ b → s * soft m θ s - (b + 1) * soft m θ (b + 1) = (1 + m * θ)⁻¹ * ∑ y ∈ Finset.Icc s b, soft m θ y * (y - m) := fun b h => by
    rw [← telescoped _ h, Finset.mul_sum]; exact Finset.sum_congr rfl fun y _ => soft_step hm h0 y
  have low : ∀ b, s ≤ b → (∑ y ∈ Finset.Icc s b, soft m θ y) * (s - m) ≤ ∑ y ∈ Finset.Icc s b, soft m θ y * (y - m) := fun b _ => by
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun y hy => mul_le_mul_of_nonneg_left ?_ (law.pos y).le
    have : (s:ℝ) ≤ y := by exact_mod_cast (Finset.mem_Icc.1 hy).1
    linarith
  rw [logSlope, le_div_iff₀ ch, div_le_iff₀ ch]
  induction b with
  | top =>
    have hs : 1 ≤ s := by simpa using hb
    have et : endSlope F t s ⊤ = s * soft m θ s := by show s * F t s = _; rw [e]
    rw [et, e, ite_eq_left rfl]
    rw [e] at ch
    constructor
    · -- the limit of the rows that end
      have lim := ((chance_limit' law s).const_mul ((1 + m * θ)⁻¹ * (s - m)))
      refine le_of_tendsto lim (eventually_atTop.2 ⟨s, fun b h => ?_⟩)
      have h2 := mul_le_mul_of_nonneg_left (low b h) a'.le
      rw [← fin b h] at h2
      have h3 : 0 ≤ ((b:ℝ) + 1) * soft m θ (b + 1) := mul_nonneg (by positivity) (law.pos _).le
      rw [chance_coe]; linarith
    · -- each mass is at least `m θ / (1 + m θ)` times the one before
      have tail := fun s => tail_sum law s
      have h2 : m * θ / (1 + m * θ) * chance (soft m θ) s ⊤ ≤ chance (soft m θ) (s + 1) ⊤ := by
        refine hasSum_le (fun y => ?_) ((tail s).mul_left _) (tail (s + 1))
        have h3 := soft_ratio hm h0 (y + s)
        have p := law.pos (y + s)
        have hy : (0:ℝ) ≤ ((y + s : ℕ) : ℝ) := Nat.cast_nonneg _
        rw [show y + (s + 1) = y + s + 1 by ring, div_mul_eq_mul_div, div_le_iff₀ a]
        have h4 : m * θ * soft m θ (y + s) * (((y + s : ℕ) : ℝ) + 1) ≤ (1 + ((y + s : ℕ) : ℝ) * θ) * m * soft m θ (y + s) := by
          have : θ * (((y + s : ℕ) : ℝ) + 1) ≤ 1 + ((y + s : ℕ) : ℝ) * θ := by linarith
          have := mul_le_mul_of_nonneg_right this (mul_pos hm p).le
          linarith
        have h5 : (0:ℝ) < ((y + s : ℕ) : ℝ) + 1 := by positivity
        refine le_of_mul_le_mul_right ?_ h5
        linarith
      have h3 : chance (soft m θ) (s + 1) ⊤ = chance (soft m θ) s ⊤ - soft m θ s := by rw [chance_top, chance_top, Finset.sum_range_succ]; ring
      rw [h3, div_mul_eq_mul_div, div_le_iff₀ a] at h2
      have h4 : soft m θ s ≤ (1 + m * θ)⁻¹ * chance (soft m θ) s ⊤ := by
        rw [inv_mul_eq_div, le_div_iff₀ a]; linarith
      have := mul_le_mul_of_nonneg_left h4 (Nat.cast_nonneg s : (0:ℝ) ≤ s)
      linarith
  | coe b =>
    have hsb : s ≤ b := by exact_mod_cast hsb
    have et : endSlope F t s (b : ℕ∞) = s * soft m θ s - (b + 1) * soft m θ (b + 1) := by show s * F t s - (b + 1) * F t (b + 1) = _; rw [e]
    rw [et, e, ite_eq_right (ENat.natCast_ne_top b), ENat.toNat_natCast, chance_coe]
    rw [fin b hsb, mul_assoc, mul_assoc]
    refine ⟨mul_le_mul_of_nonneg_left (by have := low b hsb; linarith) a'.le, mul_le_mul_of_nonneg_left ?_ a'.le⟩
    rw [mul_comm, Finset.sum_mul]
    refine Finset.sum_le_sum fun y hy => mul_le_mul_of_nonneg_left ?_ (law.pos y).le
    have : (y:ℝ) ≤ b := by exact_mod_cast (Finset.mem_Icc.1 hy).2
    linarith
where
  tail_sum {f : ℕ → ℝ} (hf : Law f) (s : ℕ) : HasSum (fun y => f (y + s)) (chance f s ⊤) := by
    rw [chance_top_eq_tsum hf.one]
    exact ((summable_nat_add_iff s).2 hf.one.summable).hasSum
  chance_limit' {f : ℕ → ℝ} (hf : Law f) (s : ℕ) : Tendsto (fun b : ℕ => chance f s (b : ℕ∞)) atTop (𝓝 (chance f s ⊤)) := CountsRowBend.chance_limit hf.one s

/-- The page's limits: at any `θ` in `[0, 1]` a best mean is at least the mean of the first counts, and at most the sum of the last counts known over the weight of the rows that end. -/
theorem best_mean_between (hr : PlainRows rows) (he : EndsAndStarts rows) (h0 : 0 ≤ θ) (h1 : θ ≤ 1) (hb : BestMean rows θ m) : survived rows / units rows ≤ m ∧ m ≤ highMean rows := by
  obtain ⟨hm, hbest⟩ := hb
  obtain ⟨F, hF, c, e⟩ := soft_climber h0
  obtain ⟨t₀, -, h2, h3, -⟩ := climber_one_best hF hr he
  -- the slope is 0 at the best mean
  have et : log m + c = t₀ := by
    by_contra hne
    have a := h3 _ hne
    have b := hbest (exp (t₀ - c)) (exp_pos _)
    rw [e (t₀ - c), sub_add_cancel] at b
    rw [← e, exp_log hm] at a
    linarith
  have ef : F t₀ = soft m θ := by rw [← et, ← e, exp_log hm]
  have zero := (h2 t₀).2 rfl
  have a : 0 < 1 + m * θ := by positivity
  have a' : 0 < (1 + m * θ)⁻¹ := inv_pos.2 a
  have slopes := fun r (mr : r ∈ rows) => row_slope hF hm h0 h1 ef (hr.legal r mr).order (tells_plain hr mr)
  obtain ⟨⟨r1, mr1, e1⟩, -⟩ := he
  have hu : 0 < units rows := List.sum_pos _ (by simpa using fun r m => (hr.legal r m).weight) (by simpa using List.ne_nil_of_mem mr1)
  have hE : 0 < (rows.map fun r => if r.b = ⊤ then 0 else r.n).sum := by
    have := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun r => if r.b = ⊤ then 0 else r.n) (fun r m => by split_ifs <;> simp [(hr.legal r m).weight.le]) ⟨r1, mr1, by simp [e1.ne, (hr.legal r1 mr1).weight]⟩
    simpa using this
  have lin : ∀ (k : List Row) (u v : Row → ℝ) (x y : ℝ), (k.map fun q => x * u q + y * v q).sum = x * (k.map u).sum + y * (k.map v).sum := sum_linear'
  constructor
  · have h4 : (rows.map fun r => (1 + m * θ)⁻¹ * (r.n * r.s) + (-((1 + m * θ)⁻¹ * m)) * r.n).sum ≤ 0 := by
      rw [← zero]
      refine List.sum_le_sum fun r mr => ?_
      have := mul_le_mul_of_nonneg_left (slopes r mr).1 (hr.legal r mr).weight.le
      linarith
    rw [lin] at h4
    rw [div_le_iff₀ hu]
    have h5 : (1 + m * θ)⁻¹ * (survived rows - m * units rows) ≤ 0 := by unfold survived units; linarith
    have := nonpos_of_mul_nonpos_right h5 a'
    linarith
  · have h4 : 0 ≤ (rows.map fun r => (1 + m * θ)⁻¹ * (r.n * lastKnown r) + (-((1 + m * θ)⁻¹ * m)) * (if r.b = ⊤ then 0 else r.n)).sum := by
      refine zero.ge.trans (List.sum_le_sum fun r mr => ?_)
      have := mul_le_mul_of_nonneg_left (slopes r mr).2 (hr.legal r mr).weight.le
      refine this.trans (le_of_eq ?_)
      by_cases hb : r.b = ⊤
      · simp only [lastKnown, hb, ite_true]; ring
      · simp only [lastKnown, hb, ite_false]; ring
    rw [lin] at h4
    rw [highMean, le_div_iff₀ hE]
    have h5 : 0 ≤ (1 + m * θ)⁻¹ * ((rows.map fun r => r.n * (lastKnown r : ℝ)).sum - m * (rows.map fun r => if r.b = ⊤ then 0 else r.n).sum) := by linarith
    have := nonneg_of_mul_nonneg_right h5 a'
    linarith
where
  sum_linear' (k : List Row) (u v : Row → ℝ) (x y : ℝ) : (k.map fun q => x * u q + y * v q).sum = x * (k.map u).sum + y * (k.map v).sum := by
    induction k with
    | nil => simp
    | cons q k ih => simp only [List.map_cons, List.sum_cons, ih]; ring

/-! ## The ranges -/

/-- The highest log-likelihood at a given `θ`, over the mean. -/
noncomputable def topMean (rows : List Row) (θ : ℝ) : ℝ := sSup (range fun t => logLik rows (soft (exp t) θ))

/-- The highest log-likelihood at a given `r`, over `p`. -/
noncomputable def topSize (rows : List Row) (r : ℝ) : ℝ := sSup (range fun t => logLik rows (negBin r (atOdds t)))

lemma top_reached {g : ℝ → ℝ} {t₀ : ℝ} (h : ∀ t, g t ≤ g t₀) : (∀ t, g t ≤ sSup (range g)) ∧ g t₀ = sSup (range g) := by
  have : IsGreatest (range g) (g t₀) := ⟨⟨t₀, rfl⟩, by rintro _ ⟨t, rfl⟩; exact h t⟩
  rw [this.csSup_eq]; exact ⟨h, rfl⟩

/-- A range of `θ` that is done, for a level `c`. -/
structure ThetaRange (rows : List Row) (c θ₀ θ₁ m₀ m₁ K : ℝ) : Prop where
  inside : 0 ≤ θ₀ ∧ θ₁ ≤ 1
  means : 0 ≤ m₀ ∧ ∀ θ ∈ Icc θ₀ θ₁, ∀ m, BestMean rows θ m → m₀ ≤ m ∧ m ≤ m₁
  bend : 0 ≤ K ∧ thetaBend rows θ₀ θ₁ m₀ m₁ ≤ K
  low : ceiling K θ₀ θ₁ (topMean rows θ₀) (topMean rows θ₁) ≤ c

/-- A range of `r` that is done, for a level `c`. -/
structure SizeRange (rows : List Row) (c r₀ r₁ K : ℝ) : Prop where
  inside : 0 < r₀
  bend : 0 ≤ K ∧ sizeBend rows r₀ ≤ K
  low : ceiling K r₀ r₁ (topSize rows r₀) (topSize rows r₁) ≤ c

lemma theta_done (hr : PlainRows rows) (he : EndsAndStarts rows) {c θ₀ θ₁ m₀ m₁ K : ℝ} (h : ThetaRange rows c θ₀ θ₁ m₀ m₁ K) (hθ : θ ∈ Icc θ₀ θ₁) (hm : 0 < m) : logLik rows (soft m θ) ≤ c := by
  have top : ∀ θ ∈ Icc θ₀ θ₁, ∃ t₀, ∀ t, logLik rows (soft (exp t) θ) ≤ logLik rows (soft (exp t₀) θ) := fun θ hθ => by
    obtain ⟨m, hm, hb⟩ := exists_best_mean hr he (h.inside.1.trans hθ.1)
    exact ⟨log m, fun t => by rw [exp_log hm]; exact hb _ (exp_pos t)⟩
  have hmax : IsMaxOver (fun θ t => logLik rows (soft (exp t) θ)) (topMean rows) θ₀ θ₁ := by
    refine ⟨fun θ hθ t => ?_, fun θ hθ => ?_⟩
    · obtain ⟨t₀, h1⟩ := top θ hθ; exact (top_reached h1).1 t
    · obtain ⟨t₀, h1⟩ := top θ hθ; exact ⟨t₀, (top_reached h1).2⟩
  have key := chord_ceiling_convex h.bend.1 hmax (fun t ⟨θ, hθ, hs⟩ => ?_) hθ
  · have := hmax.above θ hθ (log m)
    rw [exp_log hm] at this
    exact this.trans (key.trans h.low)
  · -- this mean is best at `θ`
    have best : BestMean rows θ (exp t) := ⟨exp_pos t, fun m' hm' => by
      have := hmax.above θ hθ (log m')
      rw [exp_log hm'] at this
      exact this.trans hs.ge⟩
    obtain ⟨a, b⟩ := h.means.2 θ hθ _ best
    exact theta_convex hr h.inside.1 h.inside.2 (exp_pos t) h.means.1 a b h.bend.2

lemma size_done (hr : PlainRows rows) (he : EndsAndStarts rows) {c r₀ r₁ K r p : ℝ} (h : SizeRange rows c r₀ r₁ K) (hr' : r ∈ Icc r₀ r₁) (p0 : 0 < p) (p1 : p < 1) : logLik rows (negBin r p) ≤ c := by
  have top : ∀ r ∈ Icc r₀ r₁, ∃ t₀, ∀ t, logLik rows (negBin r (atOdds t)) ≤ logLik rows (negBin r (atOdds t₀)) := fun r hr1 => by
    obtain ⟨t₀, h1, -⟩ := climber_one_best (negBin_climber (h.inside.trans_le hr1.1)) hr he
    exact ⟨t₀, fun t => h1.2 t (mem_univ t)⟩
  have hmax : IsMaxOver (fun r t => logLik rows (negBin r (atOdds t))) (topSize rows) r₀ r₁ := by
    refine ⟨fun r hr t => ?_, fun r hr => ?_⟩
    · obtain ⟨t₀, h1⟩ := top r hr; exact (top_reached h1).1 t
    · obtain ⟨t₀, h1⟩ := top r hr; exact ⟨t₀, (top_reached h1).2⟩
  have key := chord_ceiling_convex h.bend.1 hmax (fun t _ => size_convex hr h.inside (atOdds_pos t) (atOdds_lt_one t) h.bend.2) hr'
  have := hmax.above r hr' (log ((1 - p) / p))
  simp only [atOdds_log p0 p1] at this
  exact this.trans (key.trans h.low)

/-- **Theorem 15a** of counts.rst. Let some row end and some start late. Let a member have a log-likelihood `l₀` above that of every Poisson, and above the page's bound near `r = 0` at some `r' ≤ 1`. Let every `θ` in `[0, 1]` be in a range that is done for `l₀ + δ`, and every `r` in `[r', 1]` too. Then there is a best NegativeBinomial, and none is above `l₀ + δ`. -/
theorem negBin_verified (hr : PlainRows rows) (he : EndsAndStarts rows) {x : ℝ × ℝ} (hx : x ∈ NegSet) {δ r' : ℝ} (hδ : 0 ≤ δ) (hP : ∀ m, 0 ≤ m → lik rows (poisson m) < lik rows (negBin x.1 x.2)) (h0 : 0 < r') (h1 : r' ≤ 1)
    (hN : nearBound rows r' < logLik rows (negBin x.1 x.2)) (hθ : ∀ θ ∈ Icc (0:ℝ) 1, ∃ θ₀ θ₁ m₀ m₁ K, θ ∈ Icc θ₀ θ₁ ∧ ThetaRange rows (logLik rows (negBin x.1 x.2) + δ) θ₀ θ₁ m₀ m₁ K)
    (hS : ∀ r ∈ Icc r' 1, ∃ r₀ r₁ K, r ∈ Icc r₀ r₁ ∧ SizeRange rows (logLik rows (negBin x.1 x.2) + δ) r₀ r₁ K) :
    (∃ y, Highest (fun y : ℝ × ℝ => lik rows (negBin y.1 y.2)) NegSet y) ∧ ∀ y ∈ NegSet, logLik rows (negBin y.1 y.2) ≤ logLik rows (negBin x.1 x.2) + δ := by
  have lawx := negBin_law hx.1 hx.2.1 hx.2.2
  constructor
  · rw [negBin_best_iff hr]
    refine ⟨x, hx, fun m hm => (hP m hm).le, fun _ w hw => ?_⟩
    obtain ⟨⟨r1, m1, e1⟩, r2, m2, e2⟩ := he
    rcases hw.1.eq_or_lt with rfl | w0
    · rw [lik_zero_of_late hr m2 e2]; exact (lawx.lik_pos hr.legal).le
    rcases hw.2.eq_or_lt with rfl | w1
    · rw [lik_zero_of_ends hr m1 e1]; exact (lawx.lik_pos hr.legal).le
    obtain ⟨k1, k2⟩ := negBin_to_neverOr w0 w1
    have small : Tendsto (fun p => log (1 - w) / log p) (𝓝[>] 0) (𝓝 0) := by
      have h := (tendsto_inv_atBot_zero.comp tendsto_log_nhdsGT_zero).const_mul (log (1 - w))
      rw [mul_zero] at h; exact h
    refine le_of_tendsto (lik_tendsto hr k2) ?_
    filter_upwards [k1, small.eventually (gt_mem_nhds h0)] with p hp hpr
    have law := negBin_law hp.1 hp.2.1 hp.2.2
    have := below_nearBound hr hp.1 hpr.le h1 hp.2.1 hp.2.2
    exact (lik_lt_of_log law lawx hr.legal (this.trans_lt hN)).le
  · rintro ⟨r, p⟩ ⟨r0, p0, p1⟩
    simp only at r0 p0 p1 ⊢
    rcases le_or_gt r r' with h | h
    · have := below_nearBound hr r0 h h1 p0 p1
      linarith
    rcases le_or_gt r 1 with h2 | h2
    · obtain ⟨r₀, r₁, K, hmem, hd⟩ := hS r ⟨h.le, h2⟩
      exact size_done hr he hd hmem p0 p1
    · -- by `θ = 1 / r` and the mean
      have t0 : 0 < 1 / r := one_div_pos.2 r0
      obtain ⟨θ₀, θ₁, m₀, m₁, K, hmem, hd⟩ := hθ (1 / r) ⟨t0.le, by rw [div_le_one r0]; exact h2.le⟩
      have q := sub_pos.2 p1
      have m0 : 0 < r * (1 - p) / p := by positivity
      have e := soft_negBin m0 t0
      have e1 : 1 / (1 + r * (1 - p) / p * (1 / r)) = p := by field_simp; ring
      rw [one_div_one_div, e1] at e
      rw [← e]
      exact theta_done hr he hd hmem m0

end Surpyval.CountsCeilingNegBin

#print axioms Surpyval.CountsCeilingNegBin.best_mean_between
#print axioms Surpyval.CountsCeilingNegBin.negBin_verified
