import SurpyvalProofs.SolvedManyPeaksTops
import SurpyvalProofs.SolvedManyPeaksRight

/-!
# Theorem 4 of the page: all the peaks

`docs/proofs/solved_many_peaks.rst`, for the rows of a Weibull.

* `dropped_below`: (a), of a piece that is dropped only this is known, that all on it is below `H`.
* `rounds_short`: pieces can be cut round by round, each not nearer to its ends than a quarter of its length, so that no cut is at one of finitely many shapes.
* `all_peaks`: (b), after finitely many such rounds every piece is of one of the three kinds, and the pieces of the third kind with a falling slope are as many as the peaks,
  one on each.
* (c) is `never_settled` and `never_settled_at_zero` in `SolvedManyPeaksSettled.lean`, and `no_end_if_explained`, `small_end_iff` for the data for which it does not begin.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksAll

open SolvedManyPeaksMethod SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksRanges SolvedManyPeaksSettled SolvedManyPeaksRight SolvedManyPeaksFar

variable {rows : List Row}

/-- **Theorem 4 (a)** of solved_many_peaks.rst: a piece that is dropped has every peak on it below `H`. (It can hold any number of them: Theorem 8 of the counting page.) -/
theorem dropped_below (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {U : ℝ → ℝ → ℝ} {best : EReal} (hU : PieceCeiling rows U best) {s : State} {H : ℝ} {p : ℝ × ℝ} (h0 : 0 < p.1)
    (hp : p ∈ s.pieces) (hdrop : p ∉ kept U s H) {alpha b : ℝ} (ha : 0 < alpha) (hb : b ∈ Icc p.1 p.2) : logLik rows alpha b < H := by
  have : U p.1 p.2 < H := by
    by_contra hc
    exact hdrop (List.mem_filter.mpr ⟨hp, by simpa using hc⟩)
  exact ((logLik_le_highest h hD ha (h0.trans_le hb.1)).trans (hU.above _ _ _ h0 hb.1 hb.2)).trans_lt this

/-- A cut that keeps off finitely many shapes, in the middle half of a stretch. -/
lemma cut_off {Z : Set ℝ} (hZ : Z.Finite) {u v : ℝ} (huv : u < v) : ∃ x, x ∉ Z ∧ u + (v - u) / 4 < x ∧ x < v - (v - u) / 4 := by
  obtain ⟨x, hx, hn⟩ := (Ioo_infinite (show u + (v - u) / 4 < v - (v - u) / 4 by linarith)).exists_notMem_finite hZ
  exact ⟨x, hn, hx.1, hx.2⟩

/-- **Rounds of cuts** that keep off finitely many shapes: after `m` of them there are `2 ^ m` pieces, none longer than `(3 / 4) ^ m` of the whole, with no such shape at an end. -/
lemma rounds_short {Z : Set ℝ} (hZ : Z.Finite) {b₀ B : ℝ} (hb : b₀ < B) (h0 : b₀ ∉ Z) (h1 : B ∉ Z) (m : ℕ) :
    ∃ e : ℕ → ℝ, e 0 = b₀ ∧ e (2 ^ m) = B ∧ (∀ i < 2 ^ m, e i < e (i + 1) ∧ e (i + 1) - e i ≤ (3 / 4) ^ m * (B - b₀)) ∧ ∀ i ≤ 2 ^ m, e i ∉ Z := by
  induction m with
  | zero =>
    refine ⟨fun i => if i = 0 then b₀ else B, by simp, by simp, fun i hi => ?_, fun i _ => ?_⟩
    · obtain rfl : i = 0 := by simpa using hi
      simp [hb]
    · simp only; split_ifs <;> assumption
  | succ m ih =>
    obtain ⟨e, e0, e1, hs, hn⟩ := ih
    have ex : ∀ i, ∃ x, i < 2 ^ m → x ∉ Z ∧ e i + (e (i + 1) - e i) / 4 < x ∧ x < e (i + 1) - (e (i + 1) - e i) / 4 := fun i => by
      by_cases hi : i < 2 ^ m
      · obtain ⟨x, hx⟩ := cut_off hZ (hs i hi).1
        exact ⟨x, fun _ => hx⟩
      · exact ⟨0, fun hc => absurd hc hi⟩
    choose x hx using ex
    refine ⟨fun j => if j % 2 = 0 then e (j / 2) else x (j / 2), by simp [e0], by simp [pow_succ, e1], fun j hj => ?_, fun j hj => ?_⟩
    · have hj' : j / 2 < 2 ^ m := by rw [pow_succ] at hj; omega
      obtain ⟨-, x1, x2⟩ := hx _ hj'
      obtain ⟨s1, s2⟩ := hs _ hj'
      have p : (3 / 4 : ℝ) ^ (m + 1) * (B - b₀) = 3 / 4 * ((3 / 4) ^ m * (B - b₀)) := by ring
      rw [p]
      rcases Nat.mod_two_eq_zero_or_one j with c | c
      · have c2 : (j + 1) % 2 = 1 := by omega
        have c3 : (j + 1) / 2 = j / 2 := by omega
        simp only [c, c2, c3, ite_true, one_ne_zero, ite_false]
        constructor <;> linarith
      · have c2 : (j + 1) % 2 = 0 := by omega
        have c3 : (j + 1) / 2 = j / 2 + 1 := by omega
        simp only [c, c2, c3, ite_true, one_ne_zero, ite_false]
        constructor <;> linarith
    · simp only
      split_ifs with c
      · exact hn _ (by rw [pow_succ] at hj; omega)
      · exact (hx _ (by rw [pow_succ] at hj; omega)).1

/-- **Theorem 4 (b)** of solved_many_peaks.rst, for the rows of a Weibull with (D). (1) The rows have ends in the sense of the counting page's Theorems 17 and 16: some unit was watched from the
start and running at some age, some row is of the fifth kind, and some row is not explained by the latest age `P` at which a unit that entered before it was known to run. (2) `NoMeeting` and
(3) `NoCorner` hold. Then there are two ends `b₀ < B`, with no shape of slope 0 beyond them, and a length `w`, such that for *every* cut of the stretch between them into pieces shorter than `w`,
with no shape of slope 0 at an end of a piece, each piece is of one of the three kinds, the first by a test of the counting page's Theorem 18 (d) (`Tested`), and there are as many peaks as there are pieces of the third kind on which the slope goes from above
0 to below 0. And there are such cuts, after finitely many rounds in which each piece is cut in two. -/
theorem all_peaks (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (hR : ∃ row ∈ rows, row.l = 0 ∧ 0 < row.aliveAt) (h5 : ∃ row ∈ rows, row.Fifth) {P T g : ℝ} (hE : EndsAt rows P T g)
    (hA : ∃ row ∈ rows, row.Away P) (h2 : NoMeeting rows (Ioi 0)) (h3 : NoCorner rows (Ioi 0)) :
    ∃ b₀ B w : ℝ, 0 < b₀ ∧ b₀ < B ∧ 0 < w ∧ (∀ b, 0 < b → (b ≤ b₀ ∨ B ≤ b) → ¬FlatShape rows b) ∧ {b | 0 < b ∧ FlatShape rows b}.Finite ∧
      (∀ (n : ℕ) (e : ℕ → ℝ), 0 < n → e 0 = b₀ → e n = B → (∀ i < n, e i < e (i + 1) ∧ e (i + 1) - e i < w) → (∀ i ≤ n, ¬FlatShape rows (e i)) →
        ∃ φ L R : ℕ → ℝ, (∀ i < n, Tested rows (e i) (e (i + 1)) ∨ SecondKind rows (e i) (e (i + 1)) ∨ ThirdKind rows (φ i) (e i) (e (i + 1)) (L i) (R i)) ∧
          {p : ℝ × ℝ | IsPeak rows p.1 p.2}.encard = {i | i < n ∧ ThirdKind rows (φ i) (e i) (e (i + 1)) (L i) (R i) ∧ 0 < L i ∧ R i < 0}.encard) ∧
      ∃ (m : ℕ) (e : ℕ → ℝ), e 0 = b₀ ∧ e (2 ^ m) = B ∧ (∀ i < 2 ^ m, e i < e (i + 1) ∧ e (i + 1) - e i < w) ∧ ∀ i ≤ 2 ^ m, ¬FlatShape rows (e i) := by
  classical
  obtain ⟨b₀, hb₀, near, small⟩ := small_end_there h hR h5
  obtain ⟨B, large, hB⟩ := ((steep_in_the_end h hE hA).and (eventually_gt_atTop b₀)).exists
  have out : ∀ b, 0 < b → (b ≤ b₀ ∨ B ≤ b) → ¬FlatShape rows b := by
    rintro b hb (hc | hc) ⟨k, hk, hf⟩
    · exact no_flat_small h near hR small hb hc hk hf
    · exact no_flat_large h hE large hc hk hf
  obtain ⟨fin, w, hw, hall⟩ := settled_in_the_end h hD (B := B) hb₀ (fun b hb => h2 b (hb₀.trans_le hb.1)) (fun b hb => h3 b (hb₀.trans_le hb.1))
  have fin' : {b | 0 < b ∧ FlatShape rows b}.Finite := fin.subset fun b ⟨hb, hf⟩ =>
    ⟨⟨by by_contra hc; exact out b hb (Or.inl (not_le.mp hc).le) hf, by by_contra hc; exact out b hb (Or.inr (not_le.mp hc).le) hf⟩, hf⟩
  refine ⟨b₀, B, w, hb₀, hB, hw, out, fin', fun n e hn e0 e1 hs he => ?_, ?_⟩
  · have up : ∀ i j, i ≤ j → j ≤ n → e i ≤ e j := fun i j hij => by
      induction j, hij using Nat.le_induction with
      | base => exact fun _ => le_rfl
      | succ j _ ih => exact fun hj => (ih (by omega)).trans (hs j (by omega)).1.le
    have ex : ∀ i, ∃ φ L R : ℝ, i < n → Tested rows (e i) (e (i + 1)) ∨ SecondKind rows (e i) (e (i + 1)) ∨ ThirdKind rows φ (e i) (e (i + 1)) L R := fun i => by
      by_cases hi : i < n
      · rcases hall (e i) (e (i + 1)) (e0 ▸ up 0 i (by omega) hi.le) (hs i hi).1.le (e1 ▸ up (i + 1) n hi le_rfl) (hs i hi).2 (he i hi.le) (he (i + 1) hi) with c | c | ⟨φ, L, R, c⟩
        · exact ⟨0, 0, 0, fun _ => Or.inl c⟩
        · exact ⟨0, 0, 0, fun _ => Or.inr (Or.inl c)⟩
        · exact ⟨φ, L, R, fun _ => Or.inr (Or.inr c)⟩
      · exact ⟨0, 0, 0, fun hc => absurd hc hi⟩
    choose φ L R hk using ex
    exact ⟨φ, L, R, hk, peaks_counted_page h (apart_says hD) e φ L R hn (fun i hi => (hs i hi).1) (e0 ▸ near) hR (e0 ▸ small) hE (e1 ▸ large) fun i hi =>
      (hk i hi).imp_left (tested_first h (hb₀.trans_le (e0 ▸ up 0 i (by omega) hi.le)))⟩
  · have len : Tendsto (fun m : ℕ => (3 / 4 : ℝ) ^ m * (B - b₀)) atTop (𝓝 0) := by
      simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one (r := (3:ℝ) / 4) (by norm_num) (by norm_num)).mul_const (B - b₀)
    obtain ⟨m, hm⟩ := (len.eventually (gt_mem_nhds hw)).exists
    obtain ⟨e, e0, e1, hs, hn⟩ := rounds_short fin' hB (fun hc => out b₀ hb₀ (Or.inl le_rfl) hc.2) (fun hc => out B (hb₀.trans hB) (Or.inr le_rfl) hc.2) m
    have up : ∀ i ≤ 2 ^ m, b₀ ≤ e i := fun i => by
      induction i with
      | zero => exact fun _ => e0.ge
      | succ i ih => exact fun hi => (ih (by omega)).trans (hs i (by omega)).1.le
    exact ⟨m, e, e0, e1, fun i hi => ⟨(hs i hi).1, (hs i hi).2.trans_lt hm⟩, fun i hi hf => hn i hi ⟨hb₀.trans_le (up i hi), hf⟩⟩

/-- **Theorem 4 (c)**, that it does not begin: if one age explains every row, no row is as Theorem 16 of the counting page asks for. -/
theorem no_end_if_explained (he : OneAgeExplains rows) {P T g : ℝ} (hE : EndsAt rows P T g) : ¬∃ row ∈ rows, row.Away P := by
  obtain ⟨t, -, he⟩ := he
  have hP : P ≤ t := by
    obtain ⟨row, hr, h₁, h₂⟩ := hE.there
    have := he row hr
    obtain ⟨seen, l, r, n⟩ := row
    subst h₂
    cases seen with
    | failedAt x => exact this.1
    | running x => exact this h₁
    | failedBy x => exact absurd h₁ (lt_irrefl _)
    | failedBetween a b => exact this.1 h₁
  rintro ⟨row, hr, hA⟩
  have := he row hr
  obtain ⟨seen, l, r, n⟩ := row
  rcases hA with ⟨h₁, h₂, h₃⟩ | ⟨h₁, q, h₂, h₃, h₄⟩
  · cases seen with
    | failedAt x => exact absurd (hP.trans (this.2 h₃)) (not_le.mpr h₂)
    | running x => simp [Row.exact] at h₁
    | failedBy x => simp [Row.exact] at h₁
    | failedBetween a b => simp [Row.exact] at h₁
  · cases seen with
    | failedAt x => simp [Row.exact] at h₁
    | running x =>
      change r = q at h₂
      change (q : WithTop ℝ) < r at h₄
      rw [h₂] at h₄; exact absurd h₄ (lt_irrefl _)
    | failedBy x =>
      obtain rfl : x = q := by simpa [Row.goneBy] using h₂
      exact absurd (hP.trans (this h₄)) (not_le.mpr h₃)
    | failedBetween a x =>
      obtain rfl : x = q := by simpa [Row.goneBy] using h₂
      exact absurd (hP.trans (this.2 h₄)) (not_le.mpr h₃)

end Surpyval.SolvedManyPeaksAll

#print axioms Surpyval.SolvedManyPeaksAll.dropped_below
#print axioms Surpyval.SolvedManyPeaksAll.all_peaks
#print axioms Surpyval.SolvedManyPeaksAll.no_end_if_explained
