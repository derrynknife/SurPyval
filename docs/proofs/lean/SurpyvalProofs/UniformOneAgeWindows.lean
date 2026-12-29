import SurpyvalProofs.UniformAnyThree

/-!
# A Uniform on rows that one age explains, in any windows

`docs/proofs/uniform_any.rst`, "When all agree with one age", with windows. An age `c` explains a row if the unit can have failed at it: the known age is `c`, or `c` is in the range, its ends included.

* `one_age_windows_no_limit`: with a failure at a known age the likelihood has no upper limit, so there is no best answer (`one_age_windows_none`). So failures at one age alone, in any windows, have none (`failures_one_age_none`).
* `one_age_windows_level`: without one, and with some room between all starts and all ends, every law between them has the likelihood 1, the highest there is, and there are many (`one_age_windows_many`).

Left over: no known age, a range that starts at `c` and one that ends at it. Without windows no answer is the only best one (`one_age_none_single`); with windows Theorem 5 of the page says when there is one.
-/

open Real Set

namespace Surpyval.UniformOneAgeWindows

open UniformAnyDefinitions

variable {rows : List Row} {c : ℝ}

/-- A unit of which `row` is known can have failed at the age `c`. -/
def ExplainedAt (c : ℝ) (row : Row) : Prop :=
  match row.seen with
  | .failedAt x => x = c
  | .within s e => s ≤ (c : WithBot ℝ) ∧ (c : WithTop ℝ) ≤ e

/-- Near enough to `c` a range with `c` in it, or at an end of it, has at least half of a law that has `c` in the middle. -/
lemma half_near {s : WithBot ℝ} {e : WithTop ℝ} (hp : Proper s e) (hs : s ≤ (c : WithBot ℝ)) (he : (c : WithTop ℝ) ≤ e) :
    ∃ d₀ > 0, ∀ d, 0 < d → d ≤ d₀ → d ≤ len (c - d) (c + d) s e := by
  obtain ⟨x, h1, h2⟩ := hp
  induction s using WithBot.recBotCoe with
  | bot =>
    induction e using WithTop.recTopCoe with
    | top => exact ⟨1, one_pos, fun d hd _ => by rw [len_whole (by linarith)]; linarith⟩
    | coe e =>
      have he' : c ≤ e := WithTop.coe_le_coe.mp he
      refine ⟨1, one_pos, fun d hd _ => le_max_of_le_right ?_⟩
      simp only [upper, lower]
      have : c ≤ min (c + d) e := le_min (by linarith) he'
      linarith
  | coe s =>
    have hs' : s ≤ c := WithBot.coe_le_coe.mp hs
    induction e using WithTop.recTopCoe with
    | top =>
      refine ⟨1, one_pos, fun d hd _ => le_max_of_le_right ?_⟩
      simp only [upper, lower]
      have : max (c - d) s ≤ c := max_le (by linarith) hs'
      linarith
    | coe e =>
      have he' : c ≤ e := WithTop.coe_le_coe.mp he
      have hse : s < e := lt_of_lt_of_le (WithBot.coe_lt_coe.mp h1) (WithTop.coe_le_coe.mp h2)
      refine ⟨(e - s) / 2, by linarith, fun d hd hd' => le_max_of_le_right ?_⟩
      simp only [upper, lower]
      rcases le_total (c + d) e with a | a <;> rcases le_total s (c - d) with b | b
      · rw [min_eq_left a, max_eq_left b]; linarith
      · rw [min_eq_left a, max_eq_right b]; linarith
      · rw [min_eq_right a, max_eq_left b]; linarith
      · rw [min_eq_right a, max_eq_right b]; linarith

/-- Near `c` every row has a share of at least one half, and a failure at a known age a density of at least `1 / (2 d)`. -/
lemma share_near {row : Row} (hl : row.Legal) (h : ExplainedAt c row) :
    ∃ d₀ > 0, ∀ d, 0 < d → d ≤ d₀ → 1 / 2 ≤ row.share (c - d) (c + d) ∧ ((∃ x, row.seen = .failedAt x) → 1 / (2 * d) ≤ row.share (c - d) (c + d)) := by
  obtain ⟨seen, t, r, w⟩ := row
  obtain ⟨-, hl⟩ := hl
  have small : ∀ {d : ℝ}, 0 < d → ∀ (s : WithBot ℝ) (e : WithTop ℝ), len (c - d) (c + d) s e ≤ 2 * d := fun {d} hd s e => by
    have := len_mono (a := c - d) (b := c + d) (bot_le : ⊥ ≤ s) (le_top : e ≤ ⊤)
    rwa [len_whole (by linarith), show c + d - (c - d) = 2 * d by ring] at this
  cases seen with
  | failedAt x =>
    obtain rfl : x = c := h
    obtain ⟨h1, h2⟩ := hl
    have pos : ∀ d, 0 < d → 0 < len (x - d) (x + d) t r := fun d hd =>
      len_pos_of_known (by linarith) h1 h2 (by linarith) (by linarith) (Or.inl (by linarith))
    have key : ∀ d, 0 < d → 1 / (2 * d) ≤ (⟨.failedAt x, t, r, w⟩ : Row).share (x - d) (x + d) := fun d hd => by
      rw [share_failedAt (by linarith) ⟨by linarith, by linarith⟩]
      exact one_div_le_one_div_of_le (pos d hd) (small hd t r)
    refine ⟨1, one_pos, fun d hd hd' => ⟨le_trans ?_ (key d hd), fun _ => key d hd⟩⟩
    exact one_div_le_one_div_of_le (by linarith) (by linarith)
  | within s e =>
    obtain ⟨h1, h2, h3, -⟩ := hl
    obtain ⟨d₀, hd₀, H⟩ := half_near h3 h.1 h.2
    refine ⟨d₀, hd₀, fun d hd hd' => ⟨?_, fun ⟨x, hx⟩ => by simp at hx⟩⟩
    have k := H d hd hd'
    rw [share_within (by linarith), le_div_iff₀ (lt_of_lt_of_le (hd.trans_le k) (len_mono h1 h2))]
    linarith [small hd t r]

/-- **With a failure at a known age.** Any legal rows in any windows, all explained by the age `c`, one of them a failure at it. The likelihood has no upper limit. -/
theorem one_age_windows_no_limit (hl : ∀ row ∈ rows, row.Legal) (hc : ∀ row ∈ rows, ExplainedAt c row) (hk : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (M : ℝ) :
    ∃ a b, a < b ∧ M < lik rows a b := by
  -- a bound from below for the product
  have key : ∀ l : List Row, (∀ row ∈ l, row.Legal) → (∀ row ∈ l, ExplainedAt c row) → ∃ C > 0, ∃ d₀ > 0, ∀ d, 0 < d → d ≤ d₀ → C ≤ lik l (c - d) (c + d) := by
    intro l
    induction l with
    | nil => exact fun _ _ => ⟨1, one_pos, 1, one_pos, fun d _ _ => by simp [lik]⟩
    | cons row l ih =>
      intro h1 h2
      obtain ⟨C, hC, d₀, hd₀, H⟩ := ih (fun r hr => h1 r (List.mem_cons_of_mem _ hr)) fun r hr => h2 r (List.mem_cons_of_mem _ hr)
      obtain ⟨d₁, hd₁, H₁⟩ := share_near (h1 row List.mem_cons_self) (h2 row List.mem_cons_self)
      refine ⟨(1 / 2) ^ row.w * C, by positivity, min d₀ d₁, lt_min hd₀ hd₁, fun d hd hd' => ?_⟩
      rw [lik, List.map_cons, List.prod_cons]
      exact mul_le_mul (rpow_le_rpow (by norm_num) (H₁ d hd (hd'.trans (min_le_right _ _))).1 (h1 row List.mem_cons_self).1.le)
        (H d hd (hd'.trans (min_le_left _ _))) hC.le (rpow_nonneg (share_nonneg (by linarith) _) _)
  obtain ⟨row, hr, hx⟩ := hk
  obtain ⟨l₁, l₂, rfl⟩ := List.append_of_mem hr
  obtain ⟨C, hC, d₀, hd₀, H⟩ := key (l₁ ++ l₂) (fun r h => hl r (by simp only [List.mem_append, List.mem_cons] at h ⊢; tauto))
    fun r h => hc r (by simp only [List.mem_append, List.mem_cons] at h ⊢; tauto)
  obtain ⟨d₁, hd₁, H₁⟩ := share_near (hl row hr) (hc row hr)
  have hw := (hl row hr).1
  set M' := max M 1
  have hM' : 0 < M' := lt_max_of_lt_right one_pos
  -- so near that the density alone is enough
  set K := ((M' + 1) / C) ^ (1 / row.w)
  have hbase : 0 < (M' + 1) / C := div_pos (by linarith) hC
  have hK : 0 < K := rpow_pos_of_pos hbase _
  set d := min (min d₀ d₁) (1 / (2 * K))
  have hd : 0 < d := lt_min (lt_min hd₀ hd₁) (by positivity)
  refine ⟨c - d, c + d, by linarith, ?_⟩
  have e : lik (l₁ ++ row :: l₂) (c - d) (c + d) = row.share (c - d) (c + d) ^ row.w * lik (l₁ ++ l₂) (c - d) (c + d) := by
    unfold lik; simp only [List.map_append, List.map_cons, List.prod_append, List.prod_cons]; ring
  have a1 := H d hd ((min_le_left _ _).trans (min_le_left _ _))
  have a2 := (H₁ d hd ((min_le_left _ _).trans (min_le_right _ _))).2 hx
  have a3 : K ≤ 1 / (2 * d) := by
    rw [le_div_iff₀ (by positivity)]
    have : d * (2 * K) ≤ 1 := by rw [← le_div_iff₀ (by positivity)]; exact min_le_right _ _
    linarith
  have a4 : (M' + 1) / C ≤ row.share (c - d) (c + d) ^ row.w := by
    have := rpow_le_rpow hK.le (a3.trans a2) hw.le
    rwa [← rpow_mul hbase.le, one_div_mul_cancel hw.ne', rpow_one] at this
  rw [e]
  calc M ≤ M' := le_max_left _ _
    _ < (M' + 1) / C * C := by rw [div_mul_cancel₀ _ hC.ne']; linarith
    _ ≤ _ := mul_le_mul a4 a1 hC.le (hbase.le.trans a4)

/-- So there is no best answer. -/
theorem one_age_windows_none (hl : ∀ row ∈ rows, row.Legal) (hc : ∀ row ∈ rows, ExplainedAt c row) (hk : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) :
    ¬∃ a b, IsBest rows a b := by
  rintro ⟨a, b, -, h⟩
  obtain ⟨a', b', hab, hM⟩ := one_age_windows_no_limit hl hc hk (lik rows a b)
  exact absurd (h a' b' hab) (not_le.mpr hM)

/-- **Failures at one age alone**, in any windows: no Uniform is the best. -/
theorem failures_one_age_none (hl : ∀ row ∈ rows, row.Legal) (hne : rows ≠ []) (hc : ∀ row ∈ rows, row.seen = .failedAt c) : ¬∃ a b, IsBest rows a b := by
  obtain ⟨row, hr⟩ := List.exists_mem_of_ne_nil _ hne
  exact one_age_windows_none hl (fun r h => by unfold ExplainedAt; rw [hc r h]) ⟨row, hr, c, hc row hr⟩

/-- **With some room.** All rows are ranges that hold `(a, b]`, in any windows. Then this law has the likelihood 1, and it is a best answer. -/
theorem one_age_windows_level (hl : ∀ row ∈ rows, row.Legal) {a b : ℝ} (hab : a < b)
    (hr : ∀ row ∈ rows, ∃ s e, row.seen = .within s e ∧ s ≤ (a : WithBot ℝ) ∧ (b : WithTop ℝ) ≤ e) : lik rows a b = 1 ∧ IsBest rows a b := by
  have one : lik rows a b = 1 := by
    refine List.prod_eq_one fun y hy => ?_
    obtain ⟨row, hm, rfl⟩ := List.mem_map.mp hy
    obtain ⟨s, e, hse, hs, he⟩ := hr row hm
    obtain ⟨seen, t, r, w⟩ := row
    obtain rfl : seen = .within s e := hse
    obtain ⟨-, h1, h2, -⟩ := hl _ hm
    have whole : ∀ {s : WithBot ℝ} {e : WithTop ℝ}, s ≤ (a : WithBot ℝ) → (b : WithTop ℝ) ≤ e → len a b s e = b - a := fun {s e} hs he => by
      have l1 : lower a s = a := by
        induction s using WithBot.recBotCoe with
        | bot => rfl
        | coe s => exact max_eq_left (WithBot.coe_le_coe.mp hs)
      have l2 : upper b e = b := by
        induction e using WithTop.recTopCoe with
        | top => rfl
        | coe e => exact min_eq_left (WithTop.coe_le_coe.mp he)
      rw [len_eq (by rw [l1, l2]; exact hab.le), l1, l2]
    simp only at h1 h2
    rw [share_within hab, whole hs he, whole (h1.trans hs) (he.trans h2), div_self (sub_pos.mpr hab).ne', one_rpow]
  refine ⟨one, hab, fun a' b' hab' => ?_⟩
  rw [one]
  refine UniformAnyThree.lik_le_one hl (fun row hm x hx => ?_) hab'
  obtain ⟨s, e, hse, -⟩ := hr row hm
  rw [hse] at hx; simp at hx

/-- So there are many best answers: this one, and its first half. -/
theorem one_age_windows_many (hl : ∀ row ∈ rows, row.Legal) {a b : ℝ} (hab : a < b)
    (hr : ∀ row ∈ rows, ∃ s e, row.seen = .within s e ∧ s ≤ (a : WithBot ℝ) ∧ (b : WithTop ℝ) ≤ e) : IsBest rows a b ∧ IsBest rows a ((a + b) / 2) := by
  refine ⟨(one_age_windows_level hl hab hr).2, (one_age_windows_level hl (by linarith) fun row hm => ?_).2⟩
  obtain ⟨s, e, h1, h2, h3⟩ := hr row hm
  exact ⟨s, e, h1, h2, le_trans (WithTop.coe_le_coe.mpr (by linarith)) h3⟩

end Surpyval.UniformOneAgeWindows

#print axioms Surpyval.UniformOneAgeWindows.one_age_windows_no_limit
#print axioms Surpyval.UniformOneAgeWindows.one_age_windows_none
#print axioms Surpyval.UniformOneAgeWindows.failures_one_age_none
#print axioms Surpyval.UniformOneAgeWindows.one_age_windows_level
#print axioms Surpyval.UniformOneAgeWindows.one_age_windows_many
