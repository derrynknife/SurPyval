import SurpyvalProofs.OffsetsMixturesNoMemory

/-!
# An Exponential or a Rayleigh with an offset: when there is a best answer, and one peak

Theorem 2 (a) of `docs/proofs/offsets_mixtures.rst`, on exact failures from `x₁` on, one at least at `x₁`, and units still running
at any age, with weights. The offset is `x₁` or before. (A Rayleigh's density is 0 at the offset, so there an offset at `x₁` has
the likelihood 0; its offsets are those before `x₁`.)
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesOnePeak

open GeneralBest OffsetsMixturesHeld OffsetsMixturesNoMemory OffsetsMixturesNoBest
open Surpyval.LS (seenChance)

variable {ι : Type*} [Fintype ι]

/-- Exact failures from `x₁` on and units still running, with weights above 0. -/
def Plain (x₁ : ℝ) (r : OffRow) : Prop :=
  0 < r.n ∧ match r.seen with
    | .failedAt x => x₁ ≤ x
    | .running _ => True
    | _ => False

/-- The unit was seen beyond `x₁`: it failed or was still running after it. -/
def Beyond (x₁ : ℝ) (r : OffRow) : Prop :=
  match r.seen with
  | .failedAt x => x₁ < x
  | .running x => x₁ < x
  | _ => False

/-- The log-likelihood of rows with the offset `γ`. -/
noncomputable def lik (F f : ℝ → ℝ) (rows : ι → OffRow) (γ : ℝ) : ℝ :=
  ∑ i, (rows i).n * log (seenChance (fun x => F (x - γ)) (fun x => f (x - γ)) (rows i).seen)

/-- The weight of a row of exact failures, 0 for another. -/
def failW (r : OffRow) : ℝ :=
  match r.seen with
  | .failedAt _ => r.n
  | _ => 0

/-- The last age at which the unit was seen. -/
def lastAge (r : OffRow) : ℝ :=
  match r.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy x => x
  | .failedBetween _ b => b

variable {rows : ι → OffRow} {x₁ : ℝ}

omit [Fintype ι] in
lemma failW_nonneg (h : ∀ i, Plain x₁ (rows i)) (i : ι) : 0 ≤ failW (rows i) := by
  have hn := (h i).1
  unfold failW; split
  · exact hn.le
  · exact le_rfl

lemma failed_pos (h : ∀ i, Plain x₁ (rows i)) (h1 : ∃ i, (rows i).seen = .failedAt x₁) : 0 < ∑ i, failW (rows i) := by
  obtain ⟨i, hi⟩ := h1
  refine Finset.sum_pos' (fun j _ => failW_nonneg h j) ⟨i, Finset.mem_univ _, ?_⟩
  simp only [failW, hi]; exact (h i).1

/-! ## The Exponential -/

/-- The same rows, watched from the start and without an end. -/
def plainRow (r : OffRow) : WinRow := ⟨r.seen, r.n, ⊥, ⊤⟩

lemma plain_lik (h : ∀ i, Plain x₁ (rows i)) (γ rate : ℝ) : lik (expF rate) (expf rate) rows γ = expLik (fun i => plainRow (rows i)) γ rate := by
  refine Finset.sum_congr rfl fun i _ => ?_
  have h2 := (h i).2
  unfold winLik plainRow
  cases hs : (rows i).seen with
  | failedAt x => simp [inWindow, seenChance, byEnd, byStart, hs]
  | running x => simp [inWindow, seenChance, byEnd, byStart, hs]
  | failedBy x => rw [hs] at h2; exact h2.elim
  | failedBetween a b => rw [hs] at h2; exact h2.elim

omit [Fintype ι] in
lemma plain_fits (h : ∀ i, Plain x₁ (rows i)) (i : ι) : (plainRow (rows i)).Fits x₁ := by
  obtain ⟨hn, h2⟩ := h i
  refine ⟨hn, ?_⟩
  unfold plainRow
  cases hs : (rows i).seen with
  | failedAt x => rw [hs] at h2; exact ⟨h2, WithBot.bot_lt_coe _, le_top, WithTop.coe_lt_top _⟩
  | running x => exact ⟨bot_le, WithTop.coe_lt_top _, Or.inl rfl⟩
  | failedBy x => rw [hs] at h2; exact h2.elim
  | failedBetween a b => rw [hs] at h2; exact h2.elim

/-- The time that the units were seen beyond `x₁`. -/
noncomputable def timeBeyond (rows : ι → OffRow) (x₁ : ℝ) : ℝ := ∑ i, (rows i).n * (max (lastAge (rows i)) x₁ - x₁)

lemma expLik_first (h : ∀ i, Plain x₁ (rows i)) {rate : ℝ} (hr : 0 < rate) :
    expLik (fun i => plainRow (rows i)) x₁ rate = (∑ i, failW (rows i)) * log rate - rate * timeBeyond rows x₁ := by
  rw [timeBeyond, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [expLik_is hr (plain_fits h i) le_rfl]
  have h2 := (h i).2
  unfold plainRow
  cases hs : (rows i).seen with
  | failedAt x =>
    rw [hs] at h2
    simp only [expTop, start, endPart, sub_zero, log_exp, failW, hs, lastAge, max_eq_left h2]; ring
  | running x => simp only [expTop, start, endPart, sub_zero, log_exp, failW, hs, lastAge]; ring
  | failedBy x => rw [hs] at h2; exact h2.elim
  | failedBetween a b => rw [hs] at h2; exact h2.elim

lemma timeBeyond_pos_iff (h : ∀ i, Plain x₁ (rows i)) : 0 ≤ timeBeyond rows x₁ ∧ (0 < timeBeyond rows x₁ ↔ ∃ i, Beyond x₁ (rows i)) := by
  have h0 (i : ι) : 0 ≤ (rows i).n * (max (lastAge (rows i)) x₁ - x₁) :=
    mul_nonneg (h i).1.le (sub_nonneg.mpr (le_max_right _ _))
  have e (i : ι) : Beyond x₁ (rows i) ↔ x₁ < lastAge (rows i) := by
    have h2 := (h i).2
    unfold Beyond lastAge
    cases hs : (rows i).seen <;> rw [hs] at h2 <;> simp_all
  refine ⟨Finset.sum_nonneg fun i _ => h0 i, fun hp => ?_, fun ⟨i, hi⟩ => ?_⟩
  · obtain ⟨i, -, hi⟩ := Finset.exists_ne_zero_of_sum_ne_zero hp.ne'
    refine ⟨i, (e i).mpr ?_⟩
    by_contra hn
    exact hi (by rw [max_eq_right (not_lt.mp hn), sub_self, mul_zero])
  · refine Finset.sum_pos' (fun j _ => h0 j) ⟨i, Finset.mem_univ _, ?_⟩
    have := (e i).mp hi
    rw [max_eq_left this.le]; exact mul_pos (h i).1 (sub_pos.mpr this)

/-- `R log b - b T` rises up to `R / T` and falls from there. -/
lemma log_less_line {R T : ℝ} (hR : 0 < R) (hT : 0 < T) : RisesFalls (fun b => R * log b - b * T) (Ioi 0) (R / T) := by
  refine risesFalls_of_slope (g := fun b => R / b - T) (convex_Ioi 0) (div_pos hR hT) (fun b hb => ?_) (fun b hb hlt => ?_)
    fun b hb hlt => ?_
  · have hb : b ≠ 0 := ne_of_gt hb
    exact (((hasDerivAt_log hb).const_mul R).sub ((hasDerivAt_id b).mul_const T)).congr_deriv (by ring)
  · have hb : 0 < b := hb
    rw [lt_div_iff₀ hT] at hlt
    exact sub_pos.mpr ((lt_div_iff₀ hb).mpr (by linarith))
  · have hb : 0 < b := hb
    rw [div_lt_iff₀ hT] at hlt
    exact sub_neg.mpr ((div_lt_iff₀ hb).mpr (by linarith))

/-- **Theorem 2 (a)** of offsets_mixtures.rst for an Exponential: there is a highest point exactly where some unit was seen
beyond `x₁`; without one there is no upper limit; and there is no peak but the highest point, which has the offset `x₁`. -/
theorem exponential_offset_one_peak (h : ∀ i, Plain x₁ (rows i)) (h1 : ∃ i, (rows i).seen = .failedAt x₁) :
    ((∃ q, Highest (both fun γ rate => lik (expF rate) (expf rate) rows γ) (Iic x₁ ×ˢ Ioi 0) q) ↔ ∃ i, Beyond x₁ (rows i)) ∧
    ((¬∃ i, Beyond x₁ (rows i)) → ∀ C, ∃ rate, 0 < rate ∧ C < lik (expF rate) (expf rate) rows x₁) ∧
    ∀ q, IsTopOf (both fun γ rate => lik (expF rate) (expf rate) rows γ) (Iic x₁ ×ˢ Ioi 0) q →
      Highest (both fun γ rate => lik (expF rate) (expf rate) rows γ) (Iic x₁ ×ˢ Ioi 0) q ∧
      ∀ q', Highest (both fun γ rate => lik (expF rate) (expf rate) rows γ) (Iic x₁ ×ˢ Ioi 0) q' → q' = q := by
  have hR := failed_pos h h1
  obtain ⟨hT0, hT⟩ := timeBeyond_pos_iff h
  have hf := plain_fits h
  have e : (fun γ rate => lik (expF rate) (expf rate) rows γ) = expLik fun i => plainRow (rows i) := by
    funext γ rate; exact plain_lik h γ rate
  have h1' : ∃ i, (plainRow (rows i)).seen = .failedAt x₁ := h1
  obtain ⟨-, hfirst, atx⟩ := exponential_offset_first hf h1'
  have hsays : ∃ i, (plainRow (rows i)).Says x₁ := by
    obtain ⟨i, hi⟩ := h1
    exact ⟨i, rfl, by simp only [plainRow, hi]⟩
  have eq1 : ∀ rate ∈ Ioi (0 : ℝ), expLik (fun i => plainRow (rows i)) x₁ rate =
      (∑ i, failW (rows i)) * log rate - rate * timeBeyond rows x₁ := fun rate hr => expLik_first h hr
  have hfree : (¬∃ i, Beyond x₁ (rows i)) → ∀ C, ∃ rate, 0 < rate ∧ C < expLik (fun i => plainRow (rows i)) x₁ rate := by
    intro hn C
    have hT1 : timeBeyond rows x₁ = 0 := le_antisymm (not_lt.mp fun hp => hn (hT.mp hp)) hT0
    obtain ⟨rate, hr, hC⟩ := ((eventually_gt_atTop (0 : ℝ)).and
      ((tendsto_log_atTop.const_mul_atTop hR).eventually_gt_atTop C)).exists
    exact ⟨rate, hr, by rw [eq1 rate hr, hT1, mul_zero, sub_zero]; exact hC⟩
  have rf (hb : ∃ i, Beyond x₁ (rows i)) := log_less_line hR (hT.mpr hb)
  have hi1 (hb : ∃ i, Beyond x₁ (rows i)) (rate : ℝ) : Highest (expLik (fun i => plainRow (rows i)) x₁) (Ioi 0) rate ↔
      rate = (∑ i, failW (rows i)) / timeBeyond rows x₁ := by
    rw [← risesFalls_highest (rf hb)]
    refine and_congr_right fun hr => forall₂_congr fun r' hr' => ?_
    rw [eq1 rate hr, eq1 r' hr']
  rw [e]
  refine ⟨?_, fun hn C => ?_, fun q hq => ?_⟩
  · rw [hfirst]
    constructor
    · rintro ⟨rate, hr, htop⟩
      by_contra hn
      obtain ⟨r', hr', hC⟩ := hfree hn (expLik (fun i => plainRow (rows i)) x₁ rate)
      exact absurd (htop r' hr') (not_le.mpr hC)
    · exact fun hb => ⟨_, (hi1 hb _).mpr rfl⟩
  · obtain ⟨rate, hr, hC⟩ := hfree hn C
    exact ⟨rate, hr, by rw [plain_lik h]; exact hC⟩
  · obtain ⟨γ, rate⟩ := q
    obtain ⟨hγ, hq⟩ := (exponential_offset_peaks hf hsays).mp hq
    -- there is a unit beyond, as without one the curve rises for good
    have hb : ∃ i, Beyond x₁ (rows i) := by
      by_contra hn
      have hT1 : timeBeyond rows x₁ = 0 := le_antisymm (not_lt.mp fun hp => hn (hT.mp hp)) hT0
      obtain ⟨hr, ht⟩ := hq
      have hr : 0 < rate := hr
      obtain ⟨r', h2, h3⟩ := ((ht.filter_mono (nhdsWithin_le_nhds (s := Ioi rate))).and self_mem_nhdsWithin).exists
      have h3 : rate < r' := h3
      have h4 := h2 (hr.trans h3)
      rw [eq1 r' (hr.trans h3), eq1 rate hr, hT1] at h4
      have := mul_lt_mul_of_pos_left (log_lt_log hr h3) hR
      linarith
    have ht : rate = (∑ i, failW (rows i)) / timeBeyond rows x₁ := by
      refine (risesFalls_top (ordConnected_Ioi) (rf hb)).mp ⟨hq.1, ?_⟩
      filter_upwards [hq.2] with r' h' hr'
      rw [← eq1 r' hr', ← eq1 rate hq.1]; exact h' hr'
    refine ⟨(atx γ rate).mpr ⟨hγ, (hi1 hb rate).mpr ht⟩, ?_⟩
    rintro ⟨γ', r'⟩ h'
    obtain ⟨a, b⟩ := (atx γ' r').mp h'
    rw [a, hγ, (hi1 hb r').mp b, ht]

/-! ## The Rayleigh -/

/-- The chance to have failed (`Rayleigh.ff`). -/
noncomputable def rayF (sigma w : ℝ) : ℝ := if w ≤ 0 then 0 else 1 - exp (-((w / sigma) ^ 2 / 2))

/-- The density (`Rayleigh.df`). -/
noncomputable def rayf (sigma w : ℝ) : ℝ := if w ≤ 0 then 0 else w / sigma ^ 2 * exp (-((w / sigma) ^ 2 / 2))

/-- A row's term at `m = b γ`, `b = 1 / σ`, where `z = b x - m`. -/
noncomputable def rayTerm (r : OffRow) (p : ℝ × ℝ) : ℝ :=
  r.n * match r.seen with
    | .failedAt x => log p.2 + log (p.2 * x - p.1) - (p.2 * x - p.1) ^ 2 / 2
    | .running x => -(max (p.2 * x - p.1) 0 ^ 2 / 2)
    | _ => 0

/-- Where the offset is before `x₁`. -/
def cone (x₁ : ℝ) : Set (ℝ × ℝ) := {p | 0 < p.2 ∧ p.1 < p.2 * x₁}

lemma cone_convex (x₁ : ℝ) : Convex ℝ (cone x₁) := by
  have h1 : Convex ℝ {p : ℝ × ℝ | 0 < p.2} := (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.snd ℝ ℝ ℝ)
  have h2 : Convex ℝ {p : ℝ × ℝ | p.1 < p.2 * x₁} := by
    have := (convex_Ioi (0 : ℝ)).linear_preimage (x₁ • LinearMap.snd ℝ ℝ ℝ - LinearMap.fst ℝ ℝ ℝ)
    convert this using 1
    ext p; simp [mul_comm]
  exact h1.inter h2

lemma ray_is (h : ∀ i, Plain x₁ (rows i)) {γ sigma : ℝ} (hγ : γ < x₁) (hs : 0 < sigma) :
    lik (rayF sigma) (rayf sigma) rows γ = ∑ i, rayTerm (rows i) (1 / sigma * γ, 1 / sigma) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  have h2 := (h i).2
  unfold rayTerm
  cases hsn : (rows i).seen with
  | failedAt x =>
    rw [hsn] at h2
    have hw : 0 < x - γ := by have : x₁ ≤ x := h2; linarith
    simp only [seenChance, rayf, ite_eq_right (not_le.mpr hw)]
    have e1 : 1 / sigma * x - 1 / sigma * γ = (x - γ) / sigma := by ring
    have e2 : (x - γ) / sigma ^ 2 = 1 / sigma * ((x - γ) / sigma) := by field_simp
    rw [e1, e2, log_mul (by positivity) (exp_ne_zero _), log_exp, log_mul (by positivity) (by positivity)]; ring
  | running x =>
    have e1 : 1 / sigma * x - 1 / sigma * γ = (x - γ) / sigma := by ring
    simp only [seenChance, rayF, e1]
    split_ifs with hw
    · rw [max_eq_right (div_nonpos_of_nonpos_of_nonneg hw hs.le)]; simp
    · rw [max_eq_left (div_pos (not_le.mp hw) hs).le, sub_sub_cancel, log_exp]
  | failedBy x => rw [hsn] at h2; exact h2.elim
  | failedBetween a b => rw [hsn] at h2; exact h2.elim

lemma ray_mid (x : ℝ) (p q : ℝ × ℝ) (s t : ℝ) :
    (s • p + t • q).2 * x - (s • p + t • q).1 = s * (p.2 * x - p.1) + t * (q.2 * x - q.1) := by
  simp only [Prod.snd_add, Prod.smul_snd, Prod.fst_add, Prod.smul_fst, smul_eq_mul]; ring

lemma sq_mid {z w s t : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) :
    (s * z + t * w) ^ 2 ≤ s * z ^ 2 + t * w ^ 2 := by
  have : s * z ^ 2 + t * w ^ 2 - (s * z + t * w) ^ 2 = s * t * (z - w) ^ 2 := by
    obtain rfl : t = 1 - s := by linarith
    ring
  have := mul_nonneg (mul_pos hs ht).le (sq_nonneg (z - w)); linarith

/-- Between two points a row adds at least the mean of the two, and a failure at `x₁` more. -/
lemma ray_row {r : OffRow} (h : Plain x₁ r) {p q : ℝ × ℝ} (hp : p ∈ cone x₁) (hq : q ∈ cone x₁) (hne : p ≠ q) {s t : ℝ}
    (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) :
    s * rayTerm r p + t * rayTerm r q ≤ rayTerm r (s • p + t • q) ∧
      (r.seen = .failedAt x₁ → s * rayTerm r p + t * rayTerm r q < rayTerm r (s • p + t • q)) := by
  obtain ⟨seen, n⟩ := r
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  have logs {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : s * log a + t * log b ≤ log (s * a + t * b) := by
    simpa using strictConcaveOn_log_Ioi.concaveOn.2 (show a ∈ Ioi (0 : ℝ) from ha) (show b ∈ Ioi (0 : ℝ) from hb) hs.le ht.le hst
  have logs' {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a ≠ b) : s * log a + t * log b < log (s * a + t * b) := by
    simpa using strictConcaveOn_log_Ioi.2 (show a ∈ Ioi (0 : ℝ) from ha) (show b ∈ Ioi (0 : ℝ) from hb) hab hs ht hst
  cases seen with
  | failedAt x =>
    have hx : x₁ ≤ x := h
    have hz (p : ℝ × ℝ) (hp : p ∈ cone x₁) : 0 < p.2 * x - p.1 := by
      have := mul_le_mul_of_nonneg_left hx (le_of_lt hp.1); linarith [hp.2]
    have e : (s • p + t • q).2 = s * p.2 + t * q.2 := rfl
    simp only [rayTerm, ray_mid]
    rw [e]
    have a1 := logs (show 0 < p.2 from hp.1) (show 0 < q.2 from hq.1)
    have a2 := logs (hz p hp) (hz q hq)
    have a3 := sq_mid (z := p.2 * x - p.1) (w := q.2 * x - q.1) hs ht hst
    refine ⟨by nlinarith, fun _ => ?_⟩
    by_cases hb : p.2 = q.2
    · have hz' : p.2 * x - p.1 ≠ q.2 * x - q.1 := fun hc => hne (Prod.ext (by rw [hb] at hc; linarith) hb)
      have := logs' (hz p hp) (hz q hq) hz'
      nlinarith
    · have := logs' (show 0 < p.2 from hp.1) (show 0 < q.2 from hq.1) hb
      nlinarith
  | running x =>
    refine ⟨?_, fun hc => by cases hc⟩
    simp only [rayTerm, ray_mid]
    set z := p.2 * x - p.1
    set w := q.2 * x - q.1
    have h1 : max (s * z + t * w) 0 ≤ s * max z 0 + t * max w 0 :=
      max_le (add_le_add (mul_le_mul_of_nonneg_left (le_max_left _ _) hs.le) (mul_le_mul_of_nonneg_left (le_max_left _ _) ht.le))
        (add_nonneg (mul_nonneg hs.le (le_max_right _ _)) (mul_nonneg ht.le (le_max_right _ _)))
    have h2 := pow_le_pow_left₀ (le_max_right (s * z + t * w) 0) h1 2
    have h3 := sq_mid (z := max z 0) (w := max w 0) hs ht hst
    nlinarith
  | failedBy x => exact h.elim
  | failedBetween a b => exact h.elim

lemma ray_strictConcave (h : ∀ i, Plain x₁ (rows i)) (h1 : ∃ i, (rows i).seen = .failedAt x₁) :
    StrictConcaveOn ℝ (cone x₁) fun p => ∑ i, rayTerm (rows i) p := by
  refine ⟨cone_convex x₁, fun p hp q hq hne s t hs ht hst => ?_⟩
  simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  obtain ⟨i, hi⟩ := h1
  exact Finset.sum_lt_sum (fun j _ => (ray_row (h j) hp hq hne hs ht hst).1) ⟨i, Finset.mem_univ _,
    (ray_row (h i) hp hq hne hs ht hst).2 hi⟩

/-! ### A highest point -/

/-- The time from the offset `x₁ - u` to the last age at which a unit was seen. -/
noncomputable def since (rows : ι → OffRow) (x₁ u : ℝ) (i : ι) : ℝ := lastAge (rows i) - x₁ + u

/-- The weighted sum of the squares of those times, 0 for a unit that was not seen after the offset. -/
noncomputable def squares (rows : ι → OffRow) (x₁ u : ℝ) : ℝ := ∑ i, (rows i).n * max (since rows x₁ u i) 0 ^ 2

/-- The logs of the times to the failures. -/
noncomputable def logTimes (rows : ι → OffRow) (x₁ u : ℝ) : ℝ := ∑ i, failW (rows i) * log (since rows x₁ u i)

lemma ray_sum (h : ∀ i, Plain x₁ (rows i)) {u b : ℝ} (hu : 0 < u) (hb : 0 < b) :
    ∑ i, rayTerm (rows i) (b * (x₁ - u), b) =
      2 * (∑ i, failW (rows i)) * log b + logTimes rows x₁ u - b ^ 2 / 2 * squares rows x₁ u := by
  rw [logTimes, squares, Finset.mul_sum, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h2 := (h i).2
  unfold rayTerm failW since lastAge
  cases hsn : (rows i).seen with
  | failedAt x =>
    rw [hsn] at h2
    have hw : 0 < x - x₁ + u := by have : x₁ ≤ x := h2; linarith
    simp only
    rw [show b * x - b * (x₁ - u) = b * (x - x₁ + u) by ring, log_mul hb.ne' hw.ne', max_eq_left hw.le]; ring
  | running x =>
    simp only
    rw [show b * x - b * (x₁ - u) = b * (x - x₁ + u) by ring]
    have : max (b * (x - x₁ + u)) 0 = b * max (x - x₁ + u) 0 := by rw [mul_max_of_nonneg _ _ hb.le, mul_zero]
    rw [this]; ring
  | failedBy x => rw [hsn] at h2; exact h2.elim
  | failedBetween a b => rw [hsn] at h2; exact h2.elim

omit [Fintype ι] in
lemma failed_since (h : ∀ i, Plain x₁ (rows i)) {u : ℝ} {i : ι} (hi : failW (rows i) ≠ 0) :
    failW (rows i) = (rows i).n ∧ u ≤ since rows x₁ u i := by
  have h2 := (h i).2
  unfold failW at hi
  unfold failW since lastAge
  cases hsn : (rows i).seen with
  | failedAt x => rw [hsn] at h2; have : x₁ ≤ x := h2; exact ⟨rfl, by simp only; linarith⟩
  | running x => rw [hsn] at hi; exact absurd rfl hi
  | failedBy x => rw [hsn] at h2; exact h2.elim
  | failedBetween a b => rw [hsn] at h2; exact h2.elim

lemma squares_ge (h : ∀ i, Plain x₁ (rows i)) {u : ℝ} (hu : 0 < u) : (∑ i, failW (rows i)) * u ^ 2 ≤ squares rows x₁ u := by
  rw [Finset.sum_mul]
  refine Finset.sum_le_sum fun i _ => ?_
  by_cases hi : failW (rows i) = 0
  · rw [hi, zero_mul]; exact mul_nonneg (h i).1.le (sq_nonneg _)
  · obtain ⟨e, hu'⟩ := failed_since h (u := u) hi
    rw [e]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hu.le (hu'.trans (le_max_left _ _)) 2) (h i).1.le

/-- At a held offset the best `b²` is `2 R / Q`. -/
lemma best_b {R Q b : ℝ} (hR : 0 < R) (hQ : 0 < Q) (hb : 0 < b) :
    2 * R * log b - b ^ 2 / 2 * Q ≤ R * log (2 * R / Q) - R ∧
      2 * R * log √(2 * R / Q) - √(2 * R / Q) ^ 2 / 2 * Q = R * log (2 * R / Q) - R := by
  have hq : 0 < 2 * R / Q := by positivity
  constructor
  · have h1 := log_le_sub_one_of_pos (show 0 < b ^ 2 / (2 * R / Q) by positivity)
    rw [log_div (by positivity) hq.ne', log_pow] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 hR.le
    have h3 : R * (b ^ 2 / (2 * R / Q) - 1) = b ^ 2 / 2 * Q - R := by field_simp
    rw [h3] at h2; push_cast at h2; linarith
  · rw [sq_sqrt hq.le, log_sqrt hq.le]; field_simp

/-- The best value of the likelihood with the offset held at `x₁ - u`. -/
noncomputable def rayBest (rows : ι → OffRow) (x₁ u : ℝ) : ℝ :=
  (∑ i, failW (rows i)) * log (2 * (∑ i, failW (rows i)) / squares rows x₁ u) - (∑ i, failW (rows i)) + logTimes rows x₁ u

lemma squares_pos (h : ∀ i, Plain x₁ (rows i)) (h1 : ∃ i, (rows i).seen = .failedAt x₁) {u : ℝ} (hu : 0 < u) : 0 < squares rows x₁ u :=
  lt_of_lt_of_le (mul_pos (failed_pos h h1) (pow_pos hu 2)) (squares_ge h hu)

lemma rayBest_highest (h : ∀ i, Plain x₁ (rows i)) (h1 : ∃ i, (rows i).seen = .failedAt x₁) (hb : ∃ i, Beyond x₁ (rows i)) :
    ∃ u, Highest (rayBest rows x₁) (Ioi 0) u := by
  set R := ∑ i, failW (rows i) with hRdef
  have hR : 0 < R := failed_pos h h1
  have hsince (i : ι) : Continuous fun u => since rows x₁ u i := by unfold since; fun_prop
  have hQc : Continuous (squares rows x₁) := by unfold squares since; fun_prop
  have hAc : ContinuousOn (logTimes rows x₁) (Ioi 0) := by
    refine continuousOn_finsetSum _ fun i _ => ?_
    by_cases hi : failW (rows i) = 0
    · simp only [hi, zero_mul]; exact continuousOn_const
    · refine continuousOn_const.mul ((hsince i).continuousOn.log fun u hu => ?_)
      have := (failed_since h (u := u) hi).2
      have hu : 0 < u := hu
      linarith
  have hc : ContinuousOn (rayBest rows x₁) (Ioi 0) := by
    refine ((continuousOn_const.mul (ContinuousOn.log (continuousOn_const.div hQc.continuousOn ?_) ?_)).sub continuousOn_const).add hAc
    · exact fun u hu => (squares_pos h h1 hu).ne'
    · exact fun u hu => (div_pos (by positivity) (squares_pos h h1 hu)).ne'
  refine exists_highest_pos hc ?_ ?_
  · -- towards the first failure: its own term falls without a limit
    obtain ⟨k, hk⟩ := hb
    have hk' : 0 < lastAge (rows k) - x₁ := by
      have h2 := (h k).2
      unfold Beyond at hk; unfold lastAge
      cases hsn : (rows k).seen <;> rw [hsn] at hk h2 <;> first | exact sub_pos.mpr hk | exact hk.elim
    set c := (rows k).n * (lastAge (rows k) - x₁) ^ 2 with hcdef
    have hc0 : 0 < c := mul_pos (h k).1 (pow_pos hk' 2)
    have hQ (u : ℝ) (hu : 0 < u) : c ≤ squares rows x₁ u := by
      refine le_trans ?_ (Finset.single_le_sum (f := fun i => (rows i).n * max (since rows x₁ u i) 0 ^ 2)
        (fun i _ => mul_nonneg (h i).1.le (sq_nonneg _)) (Finset.mem_univ k))
      refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hk'.le ?_ 2) (h k).1.le
      exact le_trans (by unfold since; linarith) (le_max_left _ _)
    have hA : Tendsto (logTimes rows x₁) (𝓝[>] 0) atBot := by
      obtain ⟨i₁, hi₁⟩ := h1
      refine sum_tendsto_atBot Finset.univ (C := fun i => failW (rows i) * log (|lastAge (rows i) - x₁| + 1)) (fun i _ => ?_)
        (Finset.mem_univ i₁) ?_
      · filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < 1 by norm_num)] with u hu
        by_cases hi : failW (rows i) = 0
        · simp [hi]
        · refine mul_le_mul_of_nonneg_left (log_le_log (lt_of_lt_of_le hu.1 (failed_since h hi).2) ?_) (failW_nonneg h i)
          unfold since; linarith [le_abs_self (lastAge (rows i) - x₁), hu.2]
      · have e : (fun u => failW (rows i₁) * log (since rows x₁ u i₁)) = fun u => (rows i₁).n * log u := by
          funext u; simp [failW, since, lastAge, hi₁]
        rw [e]; exact tendsto_log_nhdsGT_zero.const_mul_atBot (h i₁).1
    refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ (R * log (2 * R / c) - R) hA)
    filter_upwards [self_mem_nhdsWithin] with u hu
    have hu : 0 < u := hu
    have := log_le_log (div_pos (by positivity) (squares_pos h h1 hu)) (div_le_div_of_nonneg_left (by positivity : 0 ≤ 2 * R) hc0 (hQ u hu))
    have := mul_le_mul_of_nonneg_left this hR.le
    unfold rayBest; linarith
  · -- far before: the squares win
    set D := ∑ i, |lastAge (rows i) - x₁| with hD
    have hD0 : 0 ≤ D := Finset.sum_nonneg fun _ _ => abs_nonneg _
    have hA (u : ℝ) (hu : 1 ≤ u) : logTimes rows x₁ u ≤ R * log ((D + 1) * u) := by
      rw [hRdef, Finset.sum_mul]
      refine Finset.sum_le_sum fun i _ => ?_
      by_cases hi : failW (rows i) = 0
      · simp [hi]
      · refine mul_le_mul_of_nonneg_left (log_le_log (by linarith [(failed_since h (u := u) hi).2]) ?_) (failW_nonneg h i)
        have h3 : |lastAge (rows i) - x₁| ≤ D := Finset.single_le_sum (f := fun i => |lastAge (rows i) - x₁|)
          (fun _ _ => abs_nonneg _) (Finset.mem_univ i)
        have h4 := le_abs_self (lastAge (rows i) - x₁)
        unfold since; nlinarith
    have hlim : Tendsto (fun u => R * log (2 * (D + 1)) - R - R * log u) atTop atBot := by
      have := tendsto_atBot_add_const_left atTop (R * log (2 * (D + 1)) - R)
        (tendsto_neg_atTop_atBot.comp (tendsto_log_atTop.const_mul_atTop hR))
      exact this.congr fun u => by simp only [Function.comp]; ring
    refine tendsto_atBot_mono' _ ?_ hlim
    filter_upwards [eventually_ge_atTop (1 : ℝ)] with u hu
    have hu0 : 0 < u := by linarith
    have h3 : 2 * R / squares rows x₁ u ≤ 2 / u ^ 2 := by
      rw [div_le_div_iff₀ (squares_pos h h1 hu0) (by positivity)]
      nlinarith [squares_ge h hu0]
    have h4 := mul_le_mul_of_nonneg_left (log_le_log (div_pos (by positivity) (squares_pos h h1 hu0)) h3) hR.le
    have h5 := hA u hu
    rw [show log (2 / u ^ 2) = log 2 - 2 * log u by rw [log_div (by norm_num) (by positivity), log_pow]; norm_num] at h4
    rw [log_mul (by positivity) hu0.ne'] at h5
    rw [log_mul (by norm_num) (by positivity)]
    unfold rayBest; nlinarith

/-- On a line between two points, back in the offset and `σ`, one comes to the first point. -/
lemma back_way (p p' : ℝ × ℝ) (hp : p.2 ≠ 0) :
    Tendsto (fun t : ℝ => (((1 - t) • p + t • p').1 / ((1 - t) • p + t • p').2, 1 / ((1 - t) • p + t • p').2))
      (𝓝[>] 0) (𝓝 (p.1 / p.2, 1 / p.2)) := by
  have line (x y : ℝ) : Tendsto (fun t : ℝ => (1 - t) * x + t * y) (𝓝[>] 0) (𝓝 x) := by
    have h := (by fun_prop : Continuous fun t : ℝ => (1 - t) * x + t * y).tendsto 0
    rw [sub_zero, one_mul, zero_mul, add_zero] at h
    exact h.mono_left nhdsWithin_le_nhds
  exact ((line p.1 p'.1).div (line p.2 p'.2) hp).prodMk_nhds (tendsto_const_nhds.div (line p.2 p'.2) hp)

/-- `(γ, σ)` with the offset before `x₁`. -/
def before (x₁ : ℝ) : Set (ℝ × ℝ) := Iio x₁ ×ˢ Ioi 0

/-- **Theorem 2 (a)** of offsets_mixtures.rst for a Rayleigh: there is a highest point exactly where some unit was seen beyond
`x₁`; without one there is no upper limit; and any peak is that highest point, above every other point. -/
theorem rayleigh_offset_one_peak (h : ∀ i, Plain x₁ (rows i)) (h1 : ∃ i, (rows i).seen = .failedAt x₁) :
    ((∃ q, Highest (both fun γ sigma => lik (rayF sigma) (rayf sigma) rows γ) (before x₁) q) ↔ ∃ i, Beyond x₁ (rows i)) ∧
    ((¬∃ i, Beyond x₁ (rows i)) → ∀ C, ∃ γ < x₁, ∃ sigma, 0 < sigma ∧ C < lik (rayF sigma) (rayf sigma) rows γ) ∧
    ∀ q, IsTopOf (both fun γ sigma => lik (rayF sigma) (rayf sigma) rows γ) (before x₁) q →
      ∀ q' ∈ before x₁, q' ≠ q → lik (rayF q'.2) (rayf q'.2) rows q'.1 < lik (rayF q.2) (rayf q.2) rows q.1 := by
  set R := ∑ i, failW (rows i) with hRdef
  have hR : 0 < R := failed_pos h h1
  have hfree : (¬∃ i, Beyond x₁ (rows i)) → ∀ C, ∃ γ < x₁, ∃ sigma, 0 < sigma ∧ C < lik (rayF sigma) (rayf sigma) rows γ := by
    intro hn C
    -- the offset at the distance `σ` before `x₁`
    have hlim : Tendsto (fun b => R * log b + -((∑ i, (rows i).n) / 2)) atTop atTop :=
      tendsto_atTop_add_const_right _ _ (tendsto_log_atTop.const_mul_atTop hR)
    obtain ⟨b, hb, hC⟩ := ((eventually_gt_atTop (0 : ℝ)).and (hlim.eventually_gt_atTop C)).exists
    refine ⟨x₁ - 1 / b, by have := one_div_pos.mpr hb; linarith, 1 / b, one_div_pos.mpr hb, lt_of_lt_of_le hC ?_⟩
    rw [ray_is h (by have := one_div_pos.mpr hb; linarith) (one_div_pos.mpr hb), one_div_one_div]
    rw [hRdef, Finset.sum_mul, Finset.sum_div, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    have h2 := h i
    have hni : ¬Beyond x₁ (rows i) := fun hc => hn ⟨i, hc⟩
    unfold Plain at h2
    unfold rayTerm failW
    unfold Beyond at hni
    have e (x : ℝ) : b * x - b * (x₁ - 1 / b) = b * (x - x₁) + 1 := by field_simp; ring
    cases hsn : (rows i).seen with
    | failedAt x =>
      rw [hsn] at h2 hni
      obtain rfl : x = x₁ := le_antisymm (not_lt.mp hni) h2.2
      simp only [e, sub_self, mul_zero, zero_add, log_one]
      exact le_of_eq (by ring)
    | running x =>
      rw [hsn] at hni
      have hx : x ≤ x₁ := not_lt.mp hni
      simp only [e, zero_mul, zero_add]
      have h3 : max (b * (x - x₁) + 1) 0 ≤ 1 := max_le (by nlinarith) zero_le_one
      have h4 := pow_le_pow_left₀ (le_max_right (b * (x - x₁) + 1) 0) h3 2
      have h5 := h2.1
      nlinarith
    | failedBy x => rw [hsn] at h2; exact h2.2.elim
    | failedBetween a b => rw [hsn] at h2; exact h2.2.elim
  refine ⟨⟨?_, fun hb => ?_⟩, hfree, ?_⟩
  · rintro ⟨q, -, htop⟩
    by_contra hn
    obtain ⟨γ, hγ, sigma, hs, hC⟩ := hfree hn (lik (rayF q.2) (rayf q.2) rows q.1)
    exact absurd (htop (γ, sigma) ⟨hγ, hs⟩) (not_le.mpr hC)
  · obtain ⟨u, hu, htop⟩ := rayBest_highest h h1 hb
    have hu : 0 < u := hu
    have hQ := squares_pos h h1 hu
    set b := √(2 * R / squares rows x₁ u) with hbdef
    have hb0 : 0 < b := sqrt_pos.mpr (by positivity)
    refine ⟨(x₁ - u, 1 / b), ⟨by change x₁ - u < x₁; linarith, one_div_pos.mpr hb0⟩, ?_⟩
    rintro ⟨γ, sigma⟩ ⟨hγ, hs⟩
    have hγ : γ < x₁ := hγ
    have hs : 0 < sigma := hs
    have hv : 0 < x₁ - γ := by linarith
    change lik (rayF sigma) (rayf sigma) rows γ ≤ lik (rayF (1 / b)) (rayf (1 / b)) rows (x₁ - u)
    rw [ray_is h hγ hs, ray_is h (by linarith) (one_div_pos.mpr hb0), one_div_one_div, ray_sum h hu hb0]
    have e : (1 / sigma * γ, 1 / sigma) = (1 / sigma * (x₁ - (x₁ - γ)), 1 / sigma) := by rw [sub_sub_cancel]
    rw [e, ray_sum h hv (one_div_pos.mpr hs)]
    have a1 := (best_b hR (squares_pos h h1 hv) (one_div_pos.mpr hs)).1
    have a2 := (best_b hR hQ hb0).2
    have a3 := htop (x₁ - γ) hv
    unfold rayBest at a3
    rw [← hbdef] at a2
    linarith
  · rintro ⟨γ, sigma⟩ ⟨⟨hγ, hs⟩, htop⟩ ⟨γ', sigma'⟩ ⟨hγ', hs'⟩ hne
    have hγ : γ < x₁ := hγ
    have hs : 0 < sigma := hs
    have hγ' : γ' < x₁ := hγ'
    have hs' : 0 < sigma' := hs'
    set p : ℝ × ℝ := (1 / sigma * γ, 1 / sigma) with hp
    set p' : ℝ × ℝ := (1 / sigma' * γ', 1 / sigma') with hp'
    have hpc : p ∈ cone x₁ := ⟨one_div_pos.mpr hs, mul_lt_mul_of_pos_left hγ (one_div_pos.mpr hs)⟩
    have hpc' : p' ∈ cone x₁ := ⟨one_div_pos.mpr hs', mul_lt_mul_of_pos_left hγ' (one_div_pos.mpr hs')⟩
    have hpp : p' ≠ p := fun hc => hne (by
      have e2 : 1 / sigma' = 1 / sigma := congrArg Prod.snd hc
      have e1 : 1 / sigma' * γ' = 1 / sigma * γ := congrArg Prod.fst hc
      have e3 : sigma' = sigma := by simpa using e2
      rw [e3] at e1
      have := mul_left_cancel₀ (one_div_pos.mpr hs).ne' e1
      rw [this, e3])
    change lik (rayF sigma') (rayf sigma') rows γ' < lik (rayF sigma) (rayf sigma) rows γ
    by_contra hle
    rw [not_lt, ray_is h hγ hs, ray_is h hγ' hs'] at hle
    -- the way from the peak to the other point, in the plane where the likelihood is concave
    have hway := back_way p p' (one_div_pos.mpr hs).ne'
    rw [show (p.1 / p.2, 1 / p.2) = (γ, sigma) by
      ext
      · change 1 / sigma * γ / (1 / sigma) = γ; field_simp
      · change 1 / (1 / sigma) = sigma; field_simp] at hway
    obtain ⟨t, ht, ht0, ht1⟩ := ((hway.eventually htop).and (Ioo_mem_nhdsGT (show (0 : ℝ) < 1 by norm_num))).exists
    have hsc := ray_strictConcave h h1
    have hmid := hsc.2 hpc hpc' hpp.symm (sub_pos.mpr ht1) ht0 (by ring : 1 - t + t = 1)
    obtain ⟨hm1, hm2⟩ := (cone_convex x₁) hpc hpc' (sub_pos.mpr ht1).le ht0.le (by ring : 1 - t + t = 1)
    set r := (1 - t) • p + t • p' with hr
    have hr1 : r.1 / r.2 < x₁ := by rw [div_lt_iff₀ hm1, mul_comm]; exact hm2
    have h3 := ht ⟨hr1, one_div_pos.mpr hm1⟩
    change lik (rayF (1 / r.2)) (rayf (1 / r.2)) rows (r.1 / r.2) ≤ lik (rayF sigma) (rayf sigma) rows γ at h3
    rw [ray_is h hr1 (one_div_pos.mpr hm1), ray_is h hγ hs, one_div_one_div, mul_div_cancel₀ _ hm1.ne'] at h3
    simp only [smul_eq_mul] at hmid
    have : (∑ i, rayTerm (rows i) r) ≤ ∑ i, rayTerm (rows i) p := h3
    nlinarith

end Surpyval.OffsetsMixturesOnePeak

#print axioms Surpyval.OffsetsMixturesOnePeak.exponential_offset_one_peak
#print axioms Surpyval.OffsetsMixturesOnePeak.rayleigh_offset_one_peak
