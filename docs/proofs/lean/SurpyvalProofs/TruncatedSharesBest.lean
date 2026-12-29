import SurpyvalProofs.TruncatedShares

/-!
# With a share of zeros or a limited share there is a highest point

**Theorem 20** of `docs/proofs/truncated.rst`. The rows that a free share can explain are taken away: the zeros, the
units found failed without a lower limit if the share of zeros is free, and those still running without an upper limit
if the share that never fails is. When the rows that are left have the four things of Theorem 5, there is a highest point.
The way: the log-likelihood is at most that of the rows left, less what the shares take of their windows; so the law stays in a
box, the shares stay away from 1 together, and that of the zeros from 0 (`near`, `zero_near`).
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedSharesBest

open TruncatedDefinitions TruncatedGather TruncatedRates TruncatedOneTime TruncatedLosses TruncatedEnough TruncatedFour TruncatedShares

variable {L : Law} {ι : Type*} [Fintype ι] {D : ι → ShareRow} {zi lfp : Bool}

open scoped Classical

/-- The rows that are left when those are taken away that a free share can explain: the zeros, the units found failed without a lower limit if
the share of zeros is free, and the units still running without an upper limit if that of *never* is. -/
def Left (zi lfp : Bool) : ShareRow → Prop
  | .zero _ _ => False
  | .above row => ¬ (zi = true ∧ row.starts = ⊥) ∧ ¬ (lfp = true ∧ row.stops = ⊤)

/-- Such a row above 0. -/
noncomputable def lineOf : ShareRow → LineRow
  | .zero r n => ⟨.within ⊥ r, ⊥, r, n⟩
  | .above row => row

/-- The rows that are left. -/
noncomputable def rowsLeft (D : ι → ShareRow) (zi lfp : Bool) : {i // Left zi lfp (D i)} → LineRow := fun i => lineOf (D i)

lemma window_pos {row : LineRow} (hl : row.Legal) : row.l < row.r := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact hl.2.1.trans_le hl.2.2
  | within p q => exact (hl.2.1.trans_lt hl.2.2.1).trans_le hl.2.2.2

lemma seen_pos {row : LineRow} (hl : row.Legal) {a : ℝ} (ha : 0 < a) (b : ℝ) : 0 < L.seen a b row.seen := by
  cases es : row.seen with
  | «at» y => exact L.dens_pos ha b y
  | within p q => exact L.chance_pos ha b ((legal_order hl).2.2.2 p q es)

/-- A row that is taken away adds at most 0. -/
lemma addS_gone {zi lfp : Bool} {row : ShareRow} (hl : row.Legal) (hg : ¬ Left zi lfp row) {a : ℝ} (ha : 0 < a) (b : ℝ) {s : Shares} (hs : 0 ≤ s.w0 ∧ 0 ≤ s.wi ∧ 0 < s.w)
    (hz : ∀ r n, row = .zero r n → 0 < s.w0) : addS L a b s row ≤ 0 := by
  obtain ⟨h0, hi, hw⟩ := hs
  cases row with
  | zero r n =>
    have h1 := hz r n rfl
    refine mul_nonpos_of_nonneg_of_nonpos hl.1.le (sub_nonpos.mpr (log_le_log h1 ?_))
    have := mul_pos hw (L.chance_pos ha b hl.2)
    simp only [chanceS, ite_true]; split_ifs <;> linarith
  | above row =>
    obtain ⟨o1, o2, o3, o4⟩ := legal_order hl
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => exact absurd (show Left zi lfp (.above ⟨.at y, l, r, n⟩) from ⟨fun h => absurd h.2 (by simp [LineRow.starts]), fun h => absurd h.2 (by simp [LineRow.stops])⟩) hg
    | within p q =>
      exact mul_nonpos_of_nonneg_of_nonpos hl.1.le (sub_nonpos.mpr (log_le_log (chanceS_pos ha b h0 hi hw hl.2.2.1) (chanceS_mono ha b h0 hi hw hl.2.1 hl.2.2.2)))

/-- A row that is left adds at most what it adds without the shares, less what the shares take of its window. -/
lemma addS_left {zi lfp : Bool} {row : LineRow} (hl : row.Legal) (hg : Left zi lfp (.above row)) {a : ℝ} (ha : 0 < a) (b : ℝ) {s : Shares} (hs : 0 ≤ s.w0 ∧ 0 ≤ s.wi ∧ 0 < s.w)
    (f0 : zi = false → s.w0 = 0) (fi : lfp = false → s.wi = 0) :
    addS L a b s (.above row) = L.add a b row + row.n * log (s.w * L.chance a b row.l row.r / chanceS L a b s row.l row.r) := by
  obtain ⟨h0, hi, hw⟩ := hs
  have p1 := seen_pos (L := L) hl ha b
  have p2 := L.chance_pos ha b (window_pos hl)
  have p3 := chanceS_pos (L := L) ha b h0 hi hw (window_pos hl)
  have e : seenS L a b s row.seen = s.w * L.seen a b row.seen := by
    obtain ⟨g1, g2⟩ := hg
    revert g1 g2; obtain ⟨seen, l, r, n⟩ := row
    intro g1 g2
    cases seen with
    | «at» y => simp only [seenS, Law.seen]
    | within p q =>
      have e1 : (if p = ⊥ then s.w0 else 0) = 0 := by
        split_ifs with c
        · refine f0 (Bool.eq_false_iff.mpr fun hz => g1 ⟨hz, c⟩)
        · rfl
      have e2 : (if q = ⊤ then s.wi else 0) = 0 := by
        split_ifs with c
        · refine fi (Bool.eq_false_iff.mpr fun hz => g2 ⟨hz, c⟩)
        · rfl
      simp only [seenS, chanceS, Law.seen, e1, e2, add_zero]
  simp only [addS, Law.add, e]
  rw [log_mul hw.ne' p1.ne', log_div (by positivity) p3.ne', log_mul hw.ne' p2.ne']; ring

lemma taken_le {a : ℝ} (ha : 0 < a) (b : ℝ) {s : Shares} (hs : 0 ≤ s.w0 ∧ 0 ≤ s.wi ∧ 0 < s.w) {l r : EReal} (h : l < r) :
    0 < s.w * L.chance a b l r / chanceS L a b s l r ∧ s.w * L.chance a b l r / chanceS L a b s l r ≤ 1 ∧
      (l = ⊥ → s.w * L.chance a b l r / chanceS L a b s l r ≤ s.w / (s.w + s.w0)) ∧ (r = ⊤ → s.w * L.chance a b l r / chanceS L a b s l r ≤ s.w / (s.w + s.wi)) := by
  obtain ⟨h0, hi, hw⟩ := hs
  have p2 := L.chance_pos ha b h
  have p2' := L.chance_le_one a b l r
  have p3 := chanceS_pos (L := L) ha b h0 hi hw h
  have p4 := mul_pos hw p2
  refine ⟨div_pos p4 p3, (div_le_one p3).mpr ?_, fun c => ?_, fun c => ?_⟩
  · unfold chanceS; split_ifs <;> linarith
  · rw [div_le_div_iff₀ p3 (by linarith)]
    have : s.w * L.chance a b l r + s.w0 ≤ chanceS L a b s l r := by unfold chanceS; rw [ite_eq_left c]; split_ifs <;> linarith
    nlinarith [mul_nonneg hw.le h0, mul_nonneg (mul_nonneg hw.le h0) (sub_nonneg.mpr p2')]
  · rw [div_le_div_iff₀ p3 (by linarith)]
    have : s.w * L.chance a b l r + s.wi ≤ chanceS L a b s l r := by unfold chanceS; rw [ite_eq_left c]; split_ifs <;> linarith
    nlinarith [mul_nonneg hw.le hi, mul_nonneg (mul_nonneg hw.le hi) (sub_nonneg.mpr p2')]

lemma left_spec (hD : ∀ i, (D i).Legal) (i : {i // Left zi lfp (D i)}) : (rowsLeft D zi lfp i).Legal ∧
    ∀ {a : ℝ}, 0 < a → ∀ (b : ℝ) {s : Shares}, Allowed D zi lfp s → addS L a b s (D i) = L.add a b (rowsLeft D zi lfp i) + (rowsLeft D zi lfp i).n *
      log (s.w * L.chance a b (rowsLeft D zi lfp i).l (rowsLeft D zi lfp i).r / chanceS L a b s (rowsLeft D zi lfp i).l (rowsLeft D zi lfp i).r) := by
  obtain ⟨i, hi⟩ := i
  have hl := hD i
  simp only [rowsLeft]
  cases e : D i with
  | zero r n => rw [e] at hi; exact hi.elim
  | above row => rw [e] at hi hl; exact ⟨hl, fun ha b _ hs => addS_left hl hi ha b ⟨hs.low0, hs.lowi, hs.rest⟩ hs.fixed0 hs.fixedi⟩

lemma taken_nonpos (hD : ∀ i, (D i).Legal) {a : ℝ} (ha : 0 < a) (b : ℝ) {s : Shares} (hs : Allowed D zi lfp s) (i : {i // Left zi lfp (D i)}) :
    (rowsLeft D zi lfp i).n * log (s.w * L.chance a b (rowsLeft D zi lfp i).l (rowsLeft D zi lfp i).r / chanceS L a b s (rowsLeft D zi lfp i).l (rowsLeft D zi lfp i).r) ≤ 0 := by
  have h := (left_spec (L := L) hD i).1
  have := taken_le (L := L) ha b ⟨hs.low0, hs.lowi, hs.rest⟩ (window_pos h)
  exact mul_nonpos_of_nonneg_of_nonpos h.1.le (log_nonpos this.1.le this.2.1)

lemma left_le (hD : ∀ i, (D i).Legal) {a : ℝ} (ha : 0 < a) (b : ℝ) {s : Shares} (hs : Allowed D zi lfp s) (i : {i // Left zi lfp (D i)}) :
    addS L a b s (D i) ≤ L.add a b (rowsLeft D zi lfp i) := by
  rw [(left_spec hD i).2 ha b hs]; have := taken_nonpos (L := L) hD ha b hs i; linarith

/-- The log-likelihood is at most that of the rows that are left, less what the shares take of any two of them. -/
lemma likS_le (hD : ∀ i, (D i).Legal) {a : ℝ} (ha : 0 < a) (b : ℝ) {s : Shares} (hs : Allowed D zi lfp s) (j : {i // Left zi lfp (D i)}) :
    likS L D a b s ≤ L.lik (rowsLeft D zi lfp) a b + (rowsLeft D zi lfp j).n * log (s.w * L.chance a b (rowsLeft D zi lfp j).l (rowsLeft D zi lfp j).r / chanceS L a b s (rowsLeft D zi lfp j).l (rowsLeft D zi lfp j).r) := by
  have hs' : 0 ≤ s.w0 ∧ 0 ≤ s.wi ∧ 0 < s.w := ⟨hs.low0, hs.lowi, hs.rest⟩
  -- the rows that are taken away
  have h1 : likS L D a b s ≤ ∑ i : {i // Left zi lfp (D i)}, addS L a b s (D i) := by
    unfold likS
    rw [← Fintype.sum_subtype_add_sum_subtype (fun i => Left zi lfp (D i))]
    have : ∑ i : {i // ¬ Left zi lfp (D i)}, addS L a b s (D i) ≤ 0 := Finset.sum_nonpos fun i _ =>
      addS_gone (hD i) i.2 ha b hs' fun r n e => hs.zeros ⟨i, r, n, e⟩
    linarith
  refine h1.trans ?_
  rw [Finset.sum_congr rfl fun i _ => (left_spec hD i).2 ha b hs, Finset.sum_add_distrib]
  refine add_le_add le_rfl ?_
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
  have := Finset.sum_nonpos fun i (_ : i ∈ Finset.univ.erase j) => taken_nonpos (L := L) hD ha b hs i
  linarith

/-- The log-likelihood is continuous where the law has a share above 0, and that of the zeros is above 0 if there are any. -/
lemma continuousOn_likS (hD : ∀ i, (D i).Legal) : ContinuousOn (fun p : (ℝ × ℝ) × (ℝ × ℝ) => likS L D p.1.1 p.1.2 ⟨p.2.1, p.2.2⟩)
    {p | 0 < p.1.1 ∧ 0 ≤ p.2.1 ∧ 0 ≤ p.2.2 ∧ 0 < 1 - p.2.1 - p.2.2 ∧ ((∃ i r n, D i = .zero r n) → 0 < p.2.1)} := by
  have cu : ∀ e : EReal, Continuous fun p : (ℝ × ℝ) × (ℝ × ℝ) => L.upTo p.1.1 p.1.2 e := fun e => by
    induction e with
    | bot => exact continuous_const
    | top => exact continuous_const
    | coe x => exact L.cont_F.comp (by fun_prop)
  have cc : ∀ p q : EReal, Continuous fun x : (ℝ × ℝ) × (ℝ × ℝ) => chanceS L x.1.1 x.1.2 ⟨x.2.1, x.2.2⟩ p q := fun p q => by
    refine ((Continuous.mul (by simp only [Shares.w]; fun_prop) ((cu q).sub (cu p))).add ?_).add ?_
    · split_ifs <;> fun_prop
    · split_ifs <;> fun_prop
  refine continuousOn_finsetSum _ fun i _ => ?_
  have hl := hD i
  cases e : D i with
  | zero r n =>
    rw [e] at hl
    refine continuousOn_const.mul (ContinuousOn.sub ?_ ?_)
    · exact (by fun_prop : Continuous fun x : (ℝ × ℝ) × (ℝ × ℝ) => x.2.1).continuousOn.log fun x hx => (hx.2.2.2.2 ⟨i, r, n, e⟩).ne'
    · exact (cc _ _).continuousOn.log fun x hx => (chanceS_pos (s := ⟨x.2.1, x.2.2⟩) hx.1 _ hx.2.1 hx.2.2.1 hx.2.2.2.1 hl.2).ne'
  | above row =>
    rw [e] at hl
    refine continuousOn_const.mul (ContinuousOn.sub ?_ ?_)
    · cases es : row.seen with
      | «at» y =>
        refine ContinuousOn.log ?_ fun x hx => (mul_pos hx.2.2.2.1 (L.dens_pos hx.1 _ y)).ne'
        refine (Continuous.mul (by show Continuous fun x : (ℝ × ℝ) × (ℝ × ℝ) => 1 - x.2.1 - x.2.2; fun_prop) ?_).continuousOn
        exact (by fun_prop : Continuous fun x : (ℝ × ℝ) × (ℝ × ℝ) => x.1.1).mul (L.cont.comp (by fun_prop))
      | within p q => exact (cc p q).continuousOn.log fun x hx => (chanceS_pos (s := ⟨x.2.1, x.2.2⟩) hx.1 _ hx.2.1 hx.2.2.1 hx.2.2.2.1 ((legal_order hl).2.2.2 p q es)).ne'
    · exact (cc _ _).continuousOn.log fun x hx => (chanceS_pos (s := ⟨x.2.1, x.2.2⟩) hx.1 _ hx.2.1 hx.2.2.1 hx.2.2.2.1 (window_pos hl)).ne'

/-- The box: at a point no lower than `-M` the law is in a box, and its share above a number. -/
lemma near (hT : Tame L) (hO : EndsAllowed L (rowsLeft D zi lfp)) (hD : ∀ i, (D i).Legal) (h4 : FourThings (rowsLeft D zi lfp)) {T : ℝ}
    (htop : ∀ a b, 0 < a → L.lik (rowsLeft D zi lfp) a b ≤ T) (M : ℝ) : ∃ a0 A R m, 0 < a0 ∧ 0 < m ∧ ∀ a b s, 0 < a → Allowed D zi lfp s → -M ≤ likS L D a b s →
      (a0 ≤ a ∧ a ≤ A ∧ |b| ≤ R) ∧ m ≤ s.w := by
  have hl := fun i => (left_spec (L := L) (zi := zi) (lfp := lfp) hD i).1
  obtain ⟨a0, A, R, ha0, hbox⟩ := coercive hT hO hl h4 M
  obtain ⟨i, p, hil, hip⟩ := h4.running
  obtain ⟨j, q, hjr, hjq⟩ := h4.failed
  have p0 : 0 < exp ((-M - T) / (rowsLeft D zi lfp i).n) := exp_pos _
  have pi : 0 < exp ((-M - T) / (rowsLeft D zi lfp j).n) := exp_pos _
  refine ⟨a0, A, R, 1 / (1 / exp ((-M - T) / (rowsLeft D zi lfp i).n) + 1 / exp ((-M - T) / (rowsLeft D zi lfp j).n)), ha0, by positivity, fun a b s ha hs hm => ?_⟩
  have hs' : 0 ≤ s.w0 ∧ 0 ≤ s.wi ∧ 0 < s.w := ⟨hs.low0, hs.lowi, hs.rest⟩
  have low : ∀ k : {i // Left zi lfp (D i)}, exp ((-M - T) / (rowsLeft D zi lfp k).n) ≤ s.w * L.chance a b (rowsLeft D zi lfp k).l (rowsLeft D zi lfp k).r / chanceS L a b s (rowsLeft D zi lfp k).l (rowsLeft D zi lfp k).r := fun k => by
    have h1 := likS_le (L := L) hD ha b hs k
    have h2 := htop a b ha
    have t := taken_le (L := L) ha b hs' (window_pos (hl k))
    rw [← le_log_iff_exp_le t.1, div_le_iff₀ (hl k).1]
    linarith
  refine ⟨hbox a b ha ?_, ?_⟩
  · have h1 := likS_le (L := L) hD ha b hs i
    have := taken_nonpos (L := L) hD ha b hs i
    linarith
  · have g1 := (low i).trans ((taken_le (L := L) ha b hs' (window_pos (hl i))).2.2.1 hil)
    have g2 := (low j).trans ((taken_le (L := L) ha b hs' (window_pos (hl j))).2.2.2 hjr)
    generalize exp ((-M - T) / (rowsLeft D zi lfp i).n) = c0 at *
    generalize exp ((-M - T) / (rowsLeft D zi lfp j).n) = ci at *
    obtain ⟨q0, q1, q2⟩ := hs'
    rw [le_div_iff₀ (by linarith)] at g1 g2
    have f1 : s.w + s.w0 ≤ s.w * (1 / c0) := by rw [mul_one_div, le_div_iff₀ p0]; linarith
    have f2 : s.w + s.wi ≤ s.w * (1 / ci) := by rw [mul_one_div, le_div_iff₀ pi]; linarith
    have f3 : s.w + s.w0 + s.wi = 1 := by unfold Shares.w; ring
    rw [div_le_iff₀ (by positivity)]; nlinarith

/-- With zeros, their share is above a number at such a point. -/
lemma zero_near (hD : ∀ i, (D i).Legal) {T M a0 A R m : ℝ} (hm0 : 0 < m) (ha0 : 0 < a0) (htop : ∀ a b, 0 < a → L.lik (rowsLeft D zi lfp) a b ≤ T)
    (key : ∀ a b s, 0 < a → Allowed D zi lfp s → -M ≤ likS L D a b s → (a0 ≤ a ∧ a ≤ A ∧ |b| ≤ R) ∧ m ≤ s.w) (hex : ∃ i r n, D i = .zero r n) :
    ∃ z0, 0 < z0 ∧ ∀ a b s, 0 < a → Allowed D zi lfp s → -M ≤ likS L D a b s → z0 ≤ s.w0 := by
  obtain ⟨k, r, n, e⟩ := hex
  have hk := hD k
  rw [e] at hk
  -- the chance to fail by `r`
  obtain ⟨v, hv0, hv⟩ : ∃ v, 0 < v ∧ ∀ a b, a0 ≤ a → a ≤ A → |b| ≤ R → v ≤ L.chance a b ⊥ r := by
    clear e
    induction r with
    | bot => exact absurd hk.2 (lt_irrefl _)
    | top => exact ⟨1, one_pos, fun _ _ _ _ _ => by simp [Law.chance]⟩
    | coe x =>
      refine ⟨L.F (-(A * |x| + R)), L.F_pos _, fun a b ha haA hb => ?_⟩
      simp only [Law.chance, Law.upTo_bot, Law.upTo_coe, sub_zero]
      refine L.mono.monotone ?_
      have h1 := neg_abs_le x
      have h2 := (abs_le.mp hb).1
      nlinarith [mul_le_mul_of_nonneg_right haA (abs_nonneg x), mul_le_mul_of_nonneg_left h1 (ha0.le.trans ha)]
  refine ⟨exp ((-M - T) / n) * (m * v), by positivity, fun a b s ha hs hm' => ?_⟩
  obtain ⟨⟨b1, b2, b3⟩, b4⟩ := key a b s ha hs hm'
  have hs' : 0 ≤ s.w0 ∧ 0 ≤ s.wi ∧ 0 < s.w := ⟨hs.low0, hs.lowi, hs.rest⟩
  have w0 := hs.zeros ⟨k, r, n, e⟩
  -- all but this row together are at most `T`
  have rest : likS L D a b s ≤ T + n * (log s.w0 - log (chanceS L a b s ⊥ r)) := by
    have h1 : likS L D a b s = ∑ i : {i // Left zi lfp (D i)}, addS L a b s (D i) + ∑ i : {i // ¬ Left zi lfp (D i)}, addS L a b s (D i) := by
      unfold likS; exact (Fintype.sum_subtype_add_sum_subtype (fun i => Left zi lfp (D i)) _).symm
    have nk : ¬ Left zi lfp (D k) := by rw [e]; exact fun h => h
    have h2 : ∑ i : {i // ¬ Left zi lfp (D i)}, addS L a b s (D i) ≤ addS L a b s (D k) := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (⟨k, nk⟩ : {i // ¬ Left zi lfp (D i)}))]
      have := Finset.sum_nonpos fun (i : {i // ¬ Left zi lfp (D i)}) (_ : i ∈ Finset.univ.erase ⟨k, nk⟩) =>
        addS_gone (L := L) (hD i) i.2 ha b hs' fun r n e => hs.zeros ⟨i, r, n, e⟩
      linarith
    have h3 : ∑ i : {i // Left zi lfp (D i)}, addS L a b s (D i) ≤ L.lik (rowsLeft D zi lfp) a b := Finset.sum_le_sum fun i _ => left_le hD ha b hs i
    have h4 := htop a b ha
    rw [e] at h2
    have h5 : addS L a b s (.zero r n) = n * (log s.w0 - log (chanceS L a b s ⊥ r)) := rfl
    rw [h5] at h2
    linarith
  have ch : m * v ≤ chanceS L a b s ⊥ r := by
    have h1 := mul_le_mul b4 (hv a b b1 b2 b3) hv0.le hs'.2.2.le
    have h2 := hs'.1
    have h3 := hs'.2.1
    unfold chanceS
    rw [if_pos rfl]
    split_ifs <;> linarith
  have cp := chanceS_pos (L := L) ha b hs'.1 hs'.2.1 hs'.2.2 hk.2
  have g : (-M - T) / n ≤ log (s.w0 / chanceS L a b s ⊥ r) := by
    rw [div_le_iff₀ hk.1, log_div w0.ne' cp.ne']; linarith
  have g' := (le_log_iff_exp_le (div_pos w0 cp)).mp g
  rw [le_div_iff₀ cp] at g'
  exact (mul_le_mul_of_nonneg_left ch (exp_pos _).le).trans g'

/-- The closed and bounded set. -/
def boxS (D : ι → ShareRow) (zi lfp : Bool) (a0 A R m z0 : ℝ) : Set ((ℝ × ℝ) × (ℝ × ℝ)) := ((Icc a0 A ×ˢ Icc (-R) R) ×ˢ (Icc 0 1 ×ˢ Icc 0 1)) ∩
    ({x | m ≤ 1 - x.2.1 - x.2.2} ∩ ({x | zi = false → x.2.1 = 0} ∩ ({x | lfp = false → x.2.2 = 0} ∩ {x | (∃ i r n, D i = .zero r n) → z0 ≤ x.2.1})))

lemma closed_imp {X : Type*} [TopologicalSpace X] (p : Prop) {q : X → Prop} (h : IsClosed {x | q x}) : IsClosed {x | p → q x} := by
  by_cases hp : p
  · simpa [hp] using h
  · simp [hp]

omit [Fintype ι] in
lemma compact_boxS (a0 A R m z0 : ℝ) : IsCompact (boxS D zi lfp a0 A R m z0) := by
  refine ((isCompact_Icc.prod isCompact_Icc).prod (isCompact_Icc.prod isCompact_Icc)).inter_right ?_
  have c1 : Continuous fun x : (ℝ × ℝ) × (ℝ × ℝ) => x.2.1 := by fun_prop
  have c2 : Continuous fun x : (ℝ × ℝ) × (ℝ × ℝ) => x.2.2 := by fun_prop
  refine (isClosed_le continuous_const (by fun_prop)).inter (IsClosed.inter ?_ (IsClosed.inter ?_ ?_))
  · exact closed_imp _ <| isClosed_eq c1 continuous_const
  · exact closed_imp _ <| isClosed_eq c2 continuous_const
  · exact closed_imp _ <| isClosed_le continuous_const c1

/-- Where the log-likelihood is continuous. -/
def openS (D : ι → ShareRow) : Set ((ℝ × ℝ) × (ℝ × ℝ)) := {p | 0 < p.1.1 ∧ 0 ≤ p.2.1 ∧ 0 ≤ p.2.2 ∧ 0 < 1 - p.2.1 - p.2.2 ∧ ((∃ i r n, D i = .zero r n) → 0 < p.2.1)}

omit [Fintype ι] in
lemma boxS_sub {a0 A R m z0 : ℝ} (ha0 : 0 < a0) (hm0 : 0 < m) (hz0 : 0 < z0) : boxS D zi lfp a0 A R m z0 ⊆ openS D := by
  rintro ⟨⟨a, b⟩, ⟨u, v⟩⟩ ⟨⟨⟨⟨h1, -⟩, -⟩, ⟨⟨h2, -⟩, ⟨h3, -⟩⟩⟩, h4, -, -, h5⟩
  exact ⟨lt_of_lt_of_le ha0 h1, h2, h3, lt_of_lt_of_le hm0 h4, fun h => lt_of_lt_of_le hz0 (h5 h)⟩

omit [Fintype ι] in
lemma boxS_allowed {a0 A R m z0 a b u v : ℝ} (ha0 : 0 < a0) (hm0 : 0 < m) (hz0 : 0 < z0) (h : ((a, b), (u, v)) ∈ boxS D zi lfp a0 A R m z0) :
    0 < a ∧ Allowed D zi lfp ⟨u, v⟩ := by
  obtain ⟨⟨⟨⟨h1, -⟩, -⟩, ⟨⟨h2, -⟩, ⟨h3, -⟩⟩⟩, h4, h6, h7, h5⟩ := h
  exact ⟨lt_of_lt_of_le ha0 h1, h2, h3, lt_of_lt_of_le hm0 h4, h6, h7, fun h => lt_of_lt_of_le hz0 (h5 h)⟩

/-- When all points no lower than one of them are in the closed and bounded set, there is a highest point. -/
lemma best_in_box (hD : ∀ i, (D i).Legal) {M a0 A R m z0 : ℝ} (ha0 : 0 < a0) (hm0 : 0 < m) (hz0 : 0 < z0) {s1 : Shares} (A1 : Allowed D zi lfp s1) (hM : M = -likS L D 1 0 s1)
    (inK : ∀ a b s, 0 < a → Allowed D zi lfp s → -M ≤ likS L D a b s → ((a, b), (s.w0, s.wi)) ∈ boxS D zi lfp a0 A R m z0) : ∃ a b s, IsBestS L D zi lfp a b s := by
  have sub := boxS_sub (D := D) (zi := zi) (lfp := lfp) (A := A) (R := R) ha0 hm0 hz0
  have m1 := inK 1 0 s1 one_pos A1 (by rw [hM, neg_neg])
  obtain ⟨x, hx, hmax⟩ := (compact_boxS a0 A R m z0).exists_isMaxOn ⟨_, m1⟩ ((continuousOn_likS (L := L) hD).mono sub)
  rw [isMaxOn_iff] at hmax
  obtain ⟨⟨a, b⟩, ⟨u, v⟩⟩ := x
  have top : ∀ a' b' s', ((a', b'), (s'.w0, s'.wi)) ∈ boxS D zi lfp a0 A R m z0 → likS L D a' b' s' ≤ likS L D a b ⟨u, v⟩ := by
    rintro a' b' ⟨u', v'⟩ h
    have := hmax _ h
    dsimp only at this
    exact this
  clear hmax
  refine ⟨a, b, ⟨u, v⟩, (boxS_allowed ha0 hm0 hz0 hx).1, (boxS_allowed ha0 hm0 hz0 hx).2, fun a' b' s' ha' hs' => ?_⟩
  by_cases hc : -M ≤ likS L D a' b' s'
  · exact top a' b' s' (inK a' b' s' ha' hs' hc)
  · refine (not_le.mp hc).le.trans ?_
    rw [hM, neg_neg]
    exact top 1 0 s1 m1

/-- **Theorem 20** of truncated.rst, for any law with what Theorem 5 asks: with a free share of zeros, a free share that never fails, or
both, there is a highest point when the rows that are left have the four things. -/
theorem shares_best_of_law (hT : Tame L) (hO : EndsAllowed L (rowsLeft D zi lfp)) (hD : ∀ i, (D i).Legal) (hz : (∃ i r n, D i = .zero r n) → zi = true)
    (h4 : FourThings (rowsLeft D zi lfp)) : ∃ a b s, IsBestS L D zi lfp a b s := by
  have hl := fun i => (left_spec (L := L) (zi := zi) (lfp := lfp) hD i).1
  obtain ⟨at0, bt0, -, htop⟩ := four_things hT hO hl h4
  -- a member to begin with
  obtain ⟨s1, A1⟩ : ∃ s1, Allowed D zi lfp s1 :=
    ⟨⟨if zi then 1 / 3 else 0, if lfp then 1 / 3 else 0⟩, by dsimp only; split_ifs <;> norm_num, by dsimp only; split_ifs <;> norm_num,
      by simp only [Shares.w]; split_ifs <;> norm_num, fun h => by simp [h], fun h => by simp [h], fun h => by simp [hz h]⟩
  obtain ⟨M, hM⟩ : ∃ M, M = -likS L D 1 0 s1 := ⟨_, rfl⟩
  obtain ⟨a0, A, R, m, ha0, hm0, key⟩ := near hT hO hD h4 htop M
  obtain ⟨z0, hz0, hzero⟩ : ∃ z0, 0 < z0 ∧ ((∃ i r n, D i = .zero r n) → ∀ a b s, 0 < a → Allowed D zi lfp s → -M ≤ likS L D a b s → z0 ≤ s.w0) := by
    by_cases hex : ∃ i r n, D i = .zero r n
    · obtain ⟨z0, h0, h⟩ := zero_near hD hm0 ha0 htop key hex
      exact ⟨z0, h0, fun _ => h⟩
    · exact ⟨1, one_pos, fun h => absurd h hex⟩
  have inK : ∀ a b s, 0 < a → Allowed D zi lfp s → -M ≤ likS L D a b s → ((a, b), (s.w0, s.wi)) ∈ boxS D zi lfp a0 A R m z0 := fun a b s ha hs hm' => by
    obtain ⟨⟨b1, b2, b3⟩, b4⟩ := key a b s ha hs hm'
    have h1 := hs.low0
    have h2 := hs.lowi
    have h3 := hs.rest
    simp only [Shares.w] at h3 b4
    exact ⟨⟨⟨⟨b1, b2⟩, abs_le.mp b3⟩, ⟨⟨h1, by dsimp only; linarith⟩, ⟨h2, by dsimp only; linarith⟩⟩⟩, b4, hs.fixed0, hs.fixedi, fun h => hzero h a b s ha hs hm'⟩
  exact best_in_box hD ha0 hm0 hz0 A1 hM inK

/-- **Theorem 20** of truncated.rst, for the families of the page (the GumbelLEV with its own condition on the rows that are left). Zeros in
the data need the free share of zeros. -/
theorem shares_best (F : Family) (hF : LevAllowed F (rowsLeft D zi lfp)) (hD : ∀ i, (D i).Legal) (hz : (∃ i r n, D i = .zero r n) → zi = true)
    (h4 : FourThings (rowsLeft D zi lfp)) : ∃ a b s, IsBestS F.law D zi lfp a b s :=
  shares_best_of_law F.tame hF.ends hD hz h4

end Surpyval.TruncatedSharesBest

#print axioms Surpyval.TruncatedSharesBest.shares_best_of_law
#print axioms Surpyval.TruncatedSharesBest.shares_best
