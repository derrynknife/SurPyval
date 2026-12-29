import SurpyvalProofs.OtherMeasuresOffsetChord
import SurpyvalProofs.OtherMeasuresOffsetBest
import SurpyvalProofs.GeneralLogConcave

/-!
# Spacings with an offset: a concave ceiling over a piece of offsets

`docs/proofs/other_measures.rst`, Theorem 13. On a piece of the `s` from `l` to `h` a member `(a, b, s)` is `(a, b, t)` with `t = b (s - l) / (h - l)`. `ceil` is the page's `U`: each place between two linear functions of `(a, b, t)`, each width and each slope at a tie at most a linear one.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresOffsetPiece

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.GeneralLogConcave
open Surpyval.OtherMeasuresOffsetCurve Surpyval.OtherMeasuresOffsetChord Surpyval.OtherMeasuresOffsetShape
open Surpyval.OtherMeasuresOffsetRate (FirstKnown)

/-! ## Highest values between two linear functions -/

/-- It goes with the mixtures of two points: a linear function and a number. -/
def Straight (f : ℝ × ℝ × ℝ → ℝ) : Prop := ∀ q r : ℝ × ℝ × ℝ, ∀ s t : ℝ, 0 ≤ s → 0 ≤ t → s + t = 1 → f (s • q + t • r) = s * f q + t * f r

/-- The highest value of `G p q` over `p` from `lo q` to `up q`. -/
noncomputable def cap (G : ℝ → ℝ × ℝ × ℝ → ℝ) (lo up : ℝ × ℝ × ℝ → ℝ) (q : ℝ × ℝ × ℝ) : ℝ := sSup ((fun p => G p q) '' Icc (lo q) (up q))

variable {S : Set (ℝ × ℝ × ℝ)} {G : ℝ → ℝ × ℝ × ℝ → ℝ} {lo up : ℝ × ℝ × ℝ → ℝ}

lemma le_cap {q : ℝ × ℝ × ℝ} (hc : ContinuousOn (fun p => G p q) (Icc (lo q) (up q))) {p : ℝ} (hp : p ∈ Icc (lo q) (up q)) : G p q ≤ cap G lo up q :=
  le_csSup (isCompact_Icc.image_of_continuousOn hc).bddAbove ⟨p, hp, rfl⟩

lemma cap_reached {q : ℝ × ℝ × ℝ} (hc : ContinuousOn (fun p => G p q) (Icc (lo q) (up q))) (h : lo q ≤ up q) : ∃ p ∈ Icc (lo q) (up q), cap G lo up q = G p q := by
  obtain ⟨p, hp, e⟩ := (isCompact_Icc.image_of_continuousOn hc).sSup_mem ((nonempty_Icc.2 h).image _)
  exact ⟨p, hp, e.symm⟩

lemma cap_same {q : ℝ × ℝ × ℝ} (h : lo q = up q) : cap G lo up q = G (up q) q := by simp [cap, h]

/-- The highest value of a jointly concave function over one of its variables, between two linear functions of the others, is concave in the others. -/
lemma cap_concave (hS : Convex ℝ S) (hlo : Straight lo) (hup : Straight up) (h : ∀ q ∈ S, lo q ≤ up q) (hc : ∀ q ∈ S, Continuous fun p => G p q)
    (joint : ∀ q ∈ S, ∀ r ∈ S, ∀ p p' s t : ℝ, 0 ≤ s → 0 ≤ t → s + t = 1 → s * G p q + t * G p' r ≤ G (s * p + t * p') (s • q + t • r)) : ConcaveOn ℝ S (cap G lo up) := by
  refine ⟨hS, fun q hq r hr s t hs ht hst => ?_⟩
  obtain ⟨p, hp, e⟩ := cap_reached (hc q hq).continuousOn (h q hq)
  obtain ⟨p', hp', e'⟩ := cap_reached (hc r hr).continuousOn (h r hr)
  simp only [smul_eq_mul]
  rw [e, e']
  refine (joint q hq r hr p p' s t hs ht hst).trans (le_cap (hc _ (hS hq hr hs ht hst)).continuousOn ⟨?_, ?_⟩)
  · rw [hlo q r s t hs ht hst]; exact add_le_add (mul_le_mul_of_nonneg_left hp.1 hs) (mul_le_mul_of_nonneg_left hp'.1 ht)
  · rw [hup q r s t hs ht hst]; exact add_le_add (mul_le_mul_of_nonneg_left hp.2 hs) (mul_le_mul_of_nonneg_left hp'.2 ht)

lemma straight_concave (hS : Convex ℝ S) {f : ℝ → ℝ} {T : Set ℝ} (hf : ConcaveOn ℝ T f) {g : ℝ × ℝ × ℝ → ℝ} (hg : Straight g) (hm : ∀ q ∈ S, g q ∈ T) : ConcaveOn ℝ S fun q => f (g q) := by
  refine ⟨hS, fun q hq r hr s t hs ht hst => ?_⟩
  simp only
  rw [hg q r s t hs ht hst]; exact hf.2 (hm q hq) (hm r hr) hs ht hst

/-! ## The linear functions of a piece -/

/-- `a + b α + t β`, and the same without `a`. -/
def lineAt (α β : ℝ) (q : ℝ × ℝ × ℝ) : ℝ := q.1 + q.2.1 * α + q.2.2 * β
def lineOf (α β : ℝ) (q : ℝ × ℝ × ℝ) : ℝ := q.2.1 * α + q.2.2 * β

lemma lineAt_straight (α β : ℝ) : Straight (lineAt α β) := fun q r s t _ _ _ => by
  simp only [lineAt, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
lemma lineOf_straight (α β : ℝ) : Straight (lineOf α β) := fun q r s t _ _ _ => by
  simp only [lineOf, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring

/-- By how much the scale of the age `m + d` changes over the piece: by its tangent and by its chord. -/
noncomputable def byTangent (l h d : ℝ) : ℝ := (h - l) * turn l d
noncomputable def byChord (l h d : ℝ) : ℝ := bentAge h d - bentAge l d

variable (m l h : ℝ)

/-- The linear functions below and above the place of an age, and those above the width between two and above the slope at one. -/
noncomputable def low (x : ℝ) : ℝ × ℝ × ℝ → ℝ := lineAt (bentAge l (x - m)) (if 0 < x - m then byTangent l h (x - m) else byChord l h (x - m))
noncomputable def high (x : ℝ) : ℝ × ℝ × ℝ → ℝ := lineAt (bentAge l (x - m)) (if 0 < x - m then byChord l h (x - m) else byTangent l h (x - m))
noncomputable def width (x y : ℝ) : ℝ × ℝ × ℝ → ℝ := lineOf (bentAge l (y - m) - bentAge l (x - m)) (byChord l h (y - m) - byChord l h (x - m))
noncomputable def steep (x : ℝ) : ℝ × ℝ × ℝ → ℝ := lineOf (1 / (1 + l * (x - m))) (1 / (1 + h * (x - m)) - 1 / (1 + l * (x - m)))

variable {m l h}
variable {t₀ : ℝ}

/-- A piece: from `l` to `h`, with all its offsets before `t₀`. -/
structure Piece (m l h t₀ : ℝ) : Prop where
  start : 0 ≤ l
  order : l < h
  before : 0 < 1 + h * (t₀ - m)

/-- The point of a member. -/
noncomputable def point (l h : ℝ) (q : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ := (q.1, q.2.1, q.2.1 * along l h q.2.2)

/-- The rooms of an age that is after all offsets up to `s = r`. -/
lemma room_of {r s d : ℝ} (hs : 0 ≤ s) (hsr : s ≤ r) (h : 0 < 1 + r * d) : 0 < 1 + s * d := by
  rcases le_total 0 d with c | c
  · have := mul_nonneg hs c; linarith
  · have := mul_le_mul_of_nonpos_right hsr c; linarith

namespace Piece

variable (P : Piece m l h t₀)
include P

lemma rooms {x : ℝ} (hx : t₀ ≤ x) : 0 < 1 + h * (x - m) := by
  have := mul_le_mul_of_nonneg_left (sub_le_sub_right hx m) (P.start.trans P.order.le); linarith [P.before]

/-- The place of a member is between the two. -/
lemma place_between {q : ℝ × ℝ × ℝ} (hb : 0 < q.2.1) (hs : q.2.2 ∈ Icc l h) {x : ℝ} (hx : 0 < 1 + h * (x - m)) :
    low m l h x (point l h q) ≤ place m q x ∧ place m q x ≤ high m l h x (point l h q) := by
  have rl := room_of P.start P.order.le hx
  have rs := room_of (P.start.trans hs.1) hs.2 hx
  have T := tangent_side rl rs
  have C := chord_side P.order hs rl hx
  have e : along l h q.2.2 * byTangent l h (x - m) = (q.2.2 - l) * turn l (x - m) := by
    have := (sub_pos.2 P.order).ne'; unfold along byTangent; field_simp
  unfold low high lineAt place point
  simp only
  split_ifs with c
  · have t := mul_le_mul_of_nonneg_left (T.1 c.le) hb.le
    have k := mul_le_mul_of_nonneg_left (C.1 c.le) hb.le
    constructor
    · rw [mul_assoc, e]; linarith
    · unfold byChord; linarith
  · rw [not_lt] at c
    have t := mul_le_mul_of_nonneg_left (T.2 c) hb.le
    have k := mul_le_mul_of_nonneg_left (C.2 c) hb.le
    constructor
    · unfold byChord; linarith
    · rw [mul_assoc, e]; linarith

/-- They are in order for all `t ≥ 0`. -/
lemma low_le_high {q : ℝ × ℝ × ℝ} (ht : 0 ≤ q.2.2) {x : ℝ} (hx : 0 < 1 + h * (x - m)) : low m l h x q ≤ high m l h x q := by
  have rl := room_of P.start P.order.le hx
  have T := tangent_side rl hx
  unfold low high lineAt
  split_ifs with c
  · have := mul_le_mul_of_nonneg_left (show byTangent l h (x - m) ≤ byChord l h (x - m) by unfold byTangent byChord; linarith [T.1 c.le]) ht; linarith
  · have := mul_le_mul_of_nonneg_left (show byChord l h (x - m) ≤ byTangent l h (x - m) by unfold byTangent byChord; linarith [T.2 (not_lt.1 c)]) ht; linarith

lemma width_above {q : ℝ × ℝ × ℝ} (hb : 0 < q.2.1) (hs : q.2.2 ∈ Icc l h) {x y : ℝ} (hx : t₀ ≤ x) (hxy : x ≤ y) :
    place m q y - place m q x ≤ width m l h x y (point l h q) := by
  have rx := P.rooms hx
  have ry := P.rooms (hx.trans hxy)
  have k := way_below_chord P.order hs (sub_le_sub_right hxy m) (room_of P.start P.order.le rx) (room_of P.start P.order.le ry) rx ry
  have := mul_le_mul_of_nonneg_left k hb.le
  unfold width lineOf place point byChord; simp only; linarith

lemma steep_above {q : ℝ × ℝ × ℝ} (hb : 0 < q.2.1) (hs : q.2.2 ∈ Icc l h) {x : ℝ} (hx : t₀ ≤ x) : q.2.1 / room m q x ≤ steep m l h x (point l h q) := by
  have rx := P.rooms hx
  have := mul_le_mul_of_nonneg_left (below_chord P.order hs (room_of P.start P.order.le rx) rx) hb.le
  unfold steep lineOf point room; simp only
  rw [div_eq_mul_one_div]; linarith

end Piece

/-! ## The ceiling -/

variable (K : Law) (m l h)

/-- The log of the chance of a range with its lower end at `p` and the most width. -/
noncomputable def rangeAt (x y p : ℝ) (q : ℝ × ℝ × ℝ) : ℝ := log (K.F (p + width m l h x y q) - K.F p)

/-- The page's `U`. -/
noncomputable def ceil (d : Data) (q : ℝ × ℝ × ℝ) : ℝ :=
  log (K.F (high m l h (d.x 0) q)) +
    ∑ j : Fin d.k, cap (rangeAt m l h K (d.x j.castSucc) (d.x j.succ)) (low m l h (d.x j.castSucc)) (high m l h (d.x j.castSucc)) q +
    log (1 - K.F (low m l h (d.x (Fin.last d.k)) q)) +
    ∑ j, ((d.n j : ℝ) - 1) * (cap (fun p _ => K.h p) (low m l h (d.x j)) (high m l h (d.x j)) q + log (steep m l h (d.x j) q)) +
    ∑ c, d.m c * if d.runs c then (if 0 < 1 + h * (d.age c - m) then log (1 - K.F (low m l h (d.age c) q)) else 0) else log (K.F (high m l h (d.age c) q))

/-- Where it is a number: `b > 0`, `t ≥ 0`, and the linear functions above the widths and above the slopes at the ties are above 0. -/
def Ground (d : Data) : Set (ℝ × ℝ × ℝ) :=
  {q | 0 < q.2.1 ∧ 0 ≤ q.2.2 ∧ (∀ j : Fin d.k, 0 < width m l h (d.x j.castSucc) (d.x j.succ) q) ∧ ∀ j, 2 ≤ d.n j → 0 < steep m l h (d.x j) q}

variable {K m l h} {d : Data}

lemma ground_convex : Convex ℝ (Ground m l h d) := by
  intro q hq r hr s t hs ht hst
  have key : ∀ {f : ℝ × ℝ × ℝ → ℝ}, Straight f → 0 < f q → 0 < f r → 0 < f (s • q + t • r) := fun {f} hf h1 h2 => by
    rw [hf q r s t hs ht hst]
    rcases hs.eq_or_lt with e | e
    · have : t = 1 := by linarith
      rw [← e, this]; linarith
    · exact add_pos_of_pos_of_nonneg (mul_pos e h1) (mul_nonneg ht h2.le)
  refine ⟨?_, ?_, fun j => key (lineOf_straight _ _) (hq.2.2.1 j) (hr.2.2.1 j), fun j hj => key (lineOf_straight _ _) (hq.2.2.2 j hj) (hr.2.2.2 j hj)⟩
  · exact key (f := fun q => q.2.1) (fun q r s t _ _ _ => by simp) hq.1 hr.1
  · have := add_nonneg (mul_nonneg hs hq.2.1) (mul_nonneg ht hr.2.1)
    simpa using this

/-- The law as the general lemmas have it. -/
lemma law_general (K : Law) : LogConcaveLaw K.F K.phi K.h1 where
  density := K.hasDerivAt_F
  slope := K.hasDerivAt_phi
  pos _ := exp_pos _
  falls := (strictAnti_of_hasDerivAt_neg (fun w => K.d2 w) K.bends).antitone
  low := K.tendsto_F
  high := by
    have h := (K.mirror.tendsto_F.comp tendsto_neg_atTop_atBot).const_sub 1
    rw [sub_zero] at h
    refine h.congr fun w => ?_
    have := K.F_add_S w
    rw [K.S_eq] at this
    simp only [Function.comp_apply]; linarith

lemma log_dens_concave (K : Law) : ConcaveOn ℝ univ K.h := (law_general K).log_density_concave.congr fun z _ => by simp [Law.phi]

/-- **Theorem 13** of other_measures.rst: `U` is concave. -/
theorem ceil_concave (P : Piece m l h t₀) (ht : FirstKnown d t₀) : ConcaveOn ℝ (Ground m l h d) (ceil m l h K d) := by
  have cv := ground_convex (m := m) (l := l) (h := h) (d := d)
  have L := law_general K
  have after : ∀ j, t₀ ≤ d.x j := fun j => ht.before.trans (d.ordered.monotone (Fin.zero_le j))
  have found : ∀ x, ConcaveOn ℝ (Ground m l h d) fun q => log (K.F (high m l h x q)) := fun x => straight_concave cv L.log_below_concave (lineAt_straight _ _) fun _ _ => mem_univ _
  have runs : ∀ x, ConcaveOn ℝ (Ground m l h d) fun q => log (1 - K.F (low m l h x q)) := fun x => straight_concave cv L.log_above_concave (lineAt_straight _ _) fun _ _ => mem_univ _
  have order : ∀ x, t₀ ≤ x → ∀ q ∈ Ground m l h d, low m l h x q ≤ high m l h x q := fun x hx q hq => P.low_le_high hq.2.1 (P.rooms hx)
  have ranges : ∀ j : Fin d.k, ConcaveOn ℝ (Ground m l h d) (cap (rangeAt m l h K (d.x j.castSucc) (d.x j.succ)) (low m l h (d.x j.castSucc)) (high m l h (d.x j.castSucc))) := fun j => by
    refine cap_concave cv (lineAt_straight _ _) (lineAt_straight _ _) (order _ (after _)) (fun q hq => ?_) fun q hq r hr p p' s t hs ht hst => ?_
    · have w := hq.2.2.1 j
      have cF : Continuous K.F := continuous_iff_continuousAt.2 fun w => (K.hasDerivAt_F w).continuousAt
      exact ((cF.comp (continuous_id.add continuous_const)).sub cF).log fun p => (sub_pos.2 (K.F_strictMono (lt_add_of_pos_right p w))).ne'
    · have := L.log_range_concave.2 (show (p, p + width m l h (d.x j.castSucc) (d.x j.succ) q) ∈ {q : ℝ × ℝ | q.1 < q.2} from lt_add_of_pos_right p (hq.2.2.1 j))
        (show (p', p' + width m l h (d.x j.castSucc) (d.x j.succ) r) ∈ {q : ℝ × ℝ | q.1 < q.2} from lt_add_of_pos_right p' (hr.2.2.1 j)) hs ht hst
      simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] at this
      unfold rangeAt
      have e : width m l h (d.x j.castSucc) (d.x j.succ) (s • q + t • r) = s * width m l h (d.x j.castSucc) (d.x j.succ) q + t * width m l h (d.x j.castSucc) (d.x j.succ) r := lineOf_straight _ _ q r s t hs ht hst
      rw [e, show ∀ A B : ℝ, s * p + t * p' + (s * A + t * B) = s * (p + A) + t * (p' + B) from fun A B => by ring]
      exact this
  have ties : ∀ j, ConcaveOn ℝ (Ground m l h d) fun q => ((d.n j : ℝ) - 1) * (cap (fun p _ => K.h p) (low m l h (d.x j)) (high m l h (d.x j)) q + log (steep m l h (d.x j) q)) := fun j => by
    rcases (d.some_failed j).eq_or_lt with e | e
    · have : (d.n j : ℝ) - 1 = 0 := by rw [← e]; simp
      simp only [this, zero_mul]; exact concaveOn_const 0 cv
    · have n0 : 0 ≤ (d.n j : ℝ) - 1 := by have : (1:ℝ) ≤ d.n j := by exact_mod_cast d.some_failed j
                                          linarith
      refine ((cap_concave cv (lineAt_straight _ _) (lineAt_straight _ _) (order _ (after j)) (fun q _ => ?_) fun q _ r _ p p' s t hs ht hst => ?_).add
        (straight_concave cv strictConcaveOn_log_Ioi.concaveOn (lineOf_straight _ _) fun q hq => hq.2.2.2 j e)).smul n0
      · exact continuous_iff_continuousAt.2 fun w => (K.d1 w).continuousAt
      · exact (log_dens_concave K).2 (mem_univ p) (mem_univ p') hs ht hst
  have sums : ∀ {ι : Type} [Fintype ι] {f : ι → ℝ × ℝ × ℝ → ℝ}, (∀ i, ConcaveOn ℝ (Ground m l h d) (f i)) → ConcaveOn ℝ (Ground m l h d) fun q => ∑ i, f i q := fun {ι} _ {f} hf => by
    classical
    have : ∀ s : Finset ι, ConcaveOn ℝ (Ground m l h d) fun q => ∑ i ∈ s, f i q := fun s => by
      induction s using Finset.induction_on with
      | empty => simpa using concaveOn_const (0:ℝ) cv
      | insert i s hi ih => simp only [Finset.sum_insert hi]; exact (hf i).add ih
    exact this _
  have each : ∀ c, ConcaveOn ℝ (Ground m l h d) fun q => if d.runs c then (if 0 < 1 + h * (d.age c - m) then log (1 - K.F (low m l h (d.age c) q)) else 0) else log (K.F (high m l h (d.age c) q)) := fun c => by
    by_cases h1 : d.runs c = true
    · by_cases h2 : 0 < 1 + h * (d.age c - m)
      · exact (runs (d.age c)).congr fun q _ => by simp only [h1, h2, ite_true]
      · exact (concaveOn_const (0:ℝ) cv).congr fun q _ => by simp only [h1, h2, ite_true, ite_false]
    · exact (found (d.age c)).congr fun q _ => by rw [ite_eq_right h1]
  exact ((((found _).add (sums ranges)).add (runs _)).add (sums ties)).add (sums (ι := d.C) fun c => (each c).smul (d.some_seen c).le)

/-- **Theorem 13** of other_measures.rst: at every member of the piece `U` is at least the measure. -/
theorem ceil_above (P : Piece m l h t₀) (ht : FirstKnown d t₀) {q : ℝ × ℝ × ℝ} (hb : 0 < q.2.1) (hs : q.2.2 ∈ Icc l h) :
    point l h q ∈ Ground m l h d ∧ (point l h q).2.2 ≤ (point l h q).2.1 ∧ height K m d q ≤ ceil m l h K d (point l h q) := by
  have after : ∀ j, t₀ ≤ d.x j := fun j => ht.before.trans (d.ordered.monotone (Fin.zero_le j))
  have k := along_mem P.order hs
  have hq : q ∈ Laws m t₀ := ⟨hb, P.start.trans hs.1, room_of (P.start.trans hs.1) hs.2 P.before⟩
  have wpos : ∀ j : Fin d.k, place m q (d.x j.succ) - place m q (d.x j.castSucc) ≤ width m l h (d.x j.castSucc) (d.x j.succ) (point l h q) := fun j =>
    P.width_above hb hs (after _) (d.ordered Fin.castSucc_lt_succ).le
  have wlt : ∀ j : Fin d.k, place m q (d.x j.castSucc) < place m q (d.x j.succ) := fun j => place_lt hq (after _) (d.ordered Fin.castSucc_lt_succ)
  have spos : ∀ j, 0 < q.2.1 / room m q (d.x j) := fun j => div_pos hb (room_pos hq (after j))
  have G : point l h q ∈ Ground m l h d := ⟨hb, mul_nonneg hb.le k.1, fun j => (sub_pos.2 (wlt j)).trans_le (wpos j), fun j _ => (spos j).trans_le (P.steep_above hb hs (after j))⟩
  refine ⟨G, mul_le_of_le_one_right hb.le k.2, ?_⟩
  have btw := fun x (hx : t₀ ≤ x) => P.place_between hb hs (P.rooms hx)
  have found : ∀ x, t₀ ≤ x → log (cdf K m q x) ≤ log (K.F (high m l h x (point l h q))) := fun x hx => by
    rw [cdf_eq hq hx]; exact log_le_log (K.F_pos _) (K.F_strictMono.monotone (btw x hx).2)
  have runs : ∀ x, 0 < 1 + h * (x - m) → log (1 - cdf K m q x) ≤ log (1 - K.F (low m l h x (point l h q))) := fun x hx => by
    refine log_le_log (sub_pos.2 (cdf_range q x).2) ?_
    have : cdf K m q x = K.F (place m q x) := by simp [cdf, show 0 < room m q x from room_of (P.start.trans hs.1) hs.2 hx]
    rw [this]; linarith [K.F_strictMono.monotone (P.place_between hb hs hx).1]
  unfold height Data.measure ceil
  refine add_le_add (add_le_add (add_le_add (add_le_add (found _ (after 0)) (Finset.sum_le_sum fun j _ => ?_)) (runs _ (P.rooms (after _)))) (Finset.sum_le_sum fun j _ => ?_)) (Finset.sum_le_sum fun c _ => mul_le_mul_of_nonneg_left ?_ (d.some_seen c).le)
  · rw [cdf_eq hq (after _), cdf_eq hq (after _)]
    have w := G.2.2.1 j
    have cF : Continuous K.F := continuous_iff_continuousAt.2 fun w => (K.hasDerivAt_F w).continuousAt
    refine le_trans (log_le_log (sub_pos.2 (K.F_strictMono (wlt j))) ?_) (le_cap (G := rangeAt m l h K (d.x j.castSucc) (d.x j.succ)) (Continuous.continuousOn ?_) (btw _ (after j.castSucc)))
    · have := K.F_strictMono.monotone (show place m q (d.x j.succ) ≤ place m q (d.x j.castSucc) + width m l h (d.x j.castSucc) (d.x j.succ) (point l h q) by linarith [wpos j])
      linarith
    · exact ((cF.comp (continuous_id.add continuous_const)).sub cF).log fun p => (sub_pos.2 (K.F_strictMono (lt_add_of_pos_right p w))).ne'
  · have n0 : 0 ≤ (d.n j : ℝ) - 1 := by have : (1:ℝ) ≤ d.n j := by exact_mod_cast d.some_failed j
                                        linarith
    refine mul_le_mul_of_nonneg_left ?_ n0
    rw [pdf_eq hq (after j), log_mul (K.phi_pos _).ne' (spos j).ne', Law.phi, log_exp]
    refine add_le_add (le_cap (G := fun p _ => K.h p) (Continuous.continuousOn (continuous_iff_continuousAt.2 fun w => (K.d1 w).continuousAt)) (btw _ (after j))) (log_le_log (spos j) (P.steep_above hb hs (after j)))
  · split_ifs with h1 h2
    · exact runs _ h2
    · exact log_nonpos (sub_pos.2 (cdf_range q _).2).le (by linarith [(cdf_range (K := K) (m := m) q (d.age c)).1])
    · exact found _ (ht.found c (by simpa using h1))

/-- **Theorem 13** of other_measures.rst: at `t = 0` it is the measure at `s = l`, if no offset of the piece is at or past the age of a unit still running. -/
theorem ceil_at_start (P : Piece m l h t₀) (ht : FirstKnown d t₀) (hr : ∀ c, d.runs c = true → 0 < 1 + h * (d.age c - m)) {a b : ℝ} (hb : 0 < b) : ceil m l h K d (a, b, 0) = height K m d (a, b, l) := by
  have after : ∀ j, t₀ ≤ d.x j := fun j => ht.before.trans (d.ordered.monotone (Fin.zero_le j))
  have hq : ((a, b, l) : ℝ × ℝ × ℝ) ∈ Laws m t₀ := ⟨hb, P.start, room_of P.start P.order.le P.before⟩
  have lo : ∀ x, low m l h x (a, b, 0) = place m (a, b, l) x := fun x => by simp [low, lineAt, place]
  have hi : ∀ x, high m l h x (a, b, 0) = place m (a, b, l) x := fun x => by simp [high, lineAt, place]
  have w : ∀ x y, width m l h x y (a, b, 0) = place m (a, b, l) y - place m (a, b, l) x := fun x y => by simp only [width, lineOf, place]; ring
  have s : ∀ x, steep m l h x (a, b, 0) = b / room m (a, b, l) x := fun x => by simp only [steep, lineOf, room]; ring
  unfold height Data.measure ceil
  congr 1
  · congr 1
    · congr 1
      · congr 1
        · rw [hi, cdf_eq hq (after 0)]
        · refine Finset.sum_congr rfl fun j _ => ?_
          rw [cap_same (by rw [lo, hi]), hi, rangeAt, w, cdf_eq hq (after _), cdf_eq hq (after _), add_sub_cancel]
      · rw [lo, cdf_eq hq (after _)]
    · refine Finset.sum_congr rfl fun j _ => ?_
      rw [cap_same (by rw [lo, hi]), hi, s, pdf_eq hq (after j), log_mul (K.phi_pos _).ne' (div_pos hb (room_pos hq (after j))).ne', Law.phi, log_exp]
  · refine Finset.sum_congr rfl fun c _ => ?_
    congr 1
    split_ifs with h1 h2
    · rw [lo]; simp [cdf, show 0 < room m (a, b, l) (d.age c) from room_of P.start P.order.le h2]
    · exact absurd (hr c h1) h2
    · rw [hi, cdf_eq hq (ht.found c (by simpa using h1))]

/-- After Theorem 13, *the number*: what is added to `U` is not below 0 where `0 ≤ t ≤ b`, and concave where `b > 0`. -/
theorem pushes {k₀ k₁ k₂ : ℝ} (h0 : 0 ≤ k₀) (h1 : 0 ≤ k₁) (h2 : 0 ≤ k₂) :
    (∀ q : ℝ × ℝ × ℝ, 0 < q.2.1 → 0 ≤ q.2.2 → q.2.2 ≤ q.2.1 → 0 ≤ k₀ * q.2.2 + k₁ * (q.2.1 - q.2.2) + k₂ * (q.2.2 * (q.2.1 - q.2.2) / q.2.1)) ∧
      ConcaveOn ℝ {q : ℝ × ℝ × ℝ | 0 < q.2.1} fun q => k₀ * q.2.2 + k₁ * (q.2.1 - q.2.2) + k₂ * (q.2.2 * (q.2.1 - q.2.2) / q.2.1) := by
  constructor
  · intro q hb ht htb
    have := sub_nonneg.2 htb
    positivity
  · have cv : Convex ℝ {q : ℝ × ℝ × ℝ | 0 < q.2.1} := (convex_Ioi (0:ℝ)).linear_preimage ((LinearMap.fst ℝ ℝ ℝ).comp (LinearMap.snd ℝ ℝ (ℝ × ℝ)))
    refine ⟨cv, fun q hq r hr s t hs ht hst => ?_⟩
    have hm := cv hq hr hs ht hst
    have hq : 0 < q.2.1 := hq
    have hr : 0 < r.2.1 := hr
    have hm : 0 < s * q.2.1 + t * r.2.1 := hm
    simp only [Prod.snd_add, Prod.fst_add, Prod.smul_snd, Prod.smul_fst, smul_eq_mul]
    have form : ∀ {b : ℝ}, 0 < b → ∀ t : ℝ, t * (b - t) / b = t - t ^ 2 / b := fun {b} hb t => by field_simp
    rw [form hq, form hr, form hm]
    -- `t ^ 2 / b` is convex
    have key : (s * q.2.2 + t * r.2.2) ^ 2 / (s * q.2.1 + t * r.2.1) ≤ s * (q.2.2 ^ 2 / q.2.1) + t * (r.2.2 ^ 2 / r.2.1) := by
      rw [div_le_iff₀ hm]
      have e : (s * (q.2.2 ^ 2 / q.2.1) + t * (r.2.2 ^ 2 / r.2.1)) * (s * q.2.1 + t * r.2.1) - (s * q.2.2 + t * r.2.2) ^ 2 = s * t * (q.2.2 * r.2.1 - r.2.2 * q.2.1) ^ 2 / (q.2.1 * r.2.1) := by field_simp; ring
      have : 0 ≤ s * t * (q.2.2 * r.2.1 - r.2.2 * q.2.1) ^ 2 / (q.2.1 * r.2.1) := by positivity
      linarith
    have := mul_le_mul_of_nonneg_left key h2
    linarith

/-- After Theorem 13, *the last piece*: it ends where the offset is at `t₀`, and an age there has no chord. With `t₀` the first failure `x`, the chance of failure by it and the way to the next age `y` are bounded by the chances of failure by `x` and by `y`, with the tangent at `s = l` above the place of `x`. -/
theorem last_piece {x y : ℝ} {q : ℝ × ℝ × ℝ} (hl : 0 ≤ l) (hlh : l < h) (hb : 0 < q.2.1) (hs : q.2.2 ∈ Icc l h) (hx : x ≤ m) (r : 0 < room m q x) (hxy : x < y) (ry : 0 < 1 + h * (y - m)) :
    log (cdf K m q x) ≤ log (K.F (lineAt (bentAge l (x - m)) (byTangent l h (x - m)) (point l h q))) ∧
      log (cdf K m q y - cdf K m q x) ≤ log (K.F (high m l h y (point l h q))) := by
  have hq : q ∈ Laws m x := ⟨hb, hl.trans hs.1, r⟩
  have rl : 0 < 1 + l * (x - m) := room_of hl hs.1 r
  constructor
  · rw [cdf_eq hq le_rfl]
    refine log_le_log (K.F_pos _) (K.F_strictMono.monotone ?_)
    have t := mul_le_mul_of_nonneg_left ((tangent_side rl (show 0 < 1 + q.2.2 * (x - m) from r)).2 (sub_nonpos.2 hx)) hb.le
    have e : along l h q.2.2 * byTangent l h (x - m) = (q.2.2 - l) * turn l (x - m) := by
      have := (sub_pos.2 hlh).ne'; unfold along byTangent; field_simp
    unfold lineAt place point; simp only
    rw [mul_assoc, e]; linarith
  · have P : Piece m l h y := ⟨hl, hlh, ry⟩
    have a := (P.place_between hb hs ry).2
    rw [cdf_eq hq le_rfl, cdf_eq hq hxy.le]
    refine log_le_log (sub_pos.2 (K.F_strictMono (place_lt hq le_rfl hxy))) ?_
    linarith [K.F_pos (place m q x), K.F_strictMono.monotone a]

end Surpyval.OtherMeasuresOffsetPiece

#print axioms Surpyval.OtherMeasuresOffsetPiece.ceil_concave
#print axioms Surpyval.OtherMeasuresOffsetPiece.ceil_above
#print axioms Surpyval.OtherMeasuresOffsetPiece.ceil_at_start
#print axioms Surpyval.OtherMeasuresOffsetPiece.last_piece
