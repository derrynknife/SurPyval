import SurpyvalProofs.CountsBetaExists
import SurpyvalProofs.GeneralBest

/-!
# One peak of the BetaGeometric at each `theta`

**Theorem 8** of `docs/proofs/counts.rst`: `betaGeo_concave_at_theta`, `betaGeo_one_best_at_theta`. The chance to pass a trial is linear in `pi`, and falls. So a product of such chances is convex (`passAll_convex`), 1 less it is concave, and so are the logs.
-/

open Real Set Filter Topology

namespace Surpyval.CountsBetaPeak

open CountsDefinitions CountsOneNumber CountsLaws CountsMembers CountsPoissonGeometric CountsTrials CountsBetaExists

variable {rows : List Row} {theta : ℝ}

lemma passes_eq (ht : 0 ≤ theta) (pi : ℝ) (j : ℕ) : passes pi theta j = 1 - pi * (1 + j * theta)⁻¹ := by
  have := one_sub_passes (pi := pi) ht j
  rw [div_eq_mul_inv] at this; linarith

lemma passes_antitone (ht : 0 ≤ theta) (j : ℕ) : Antitone fun pi => passes pi theta j := by
  intro a b hab
  simp only [passes_eq ht]
  have : 0 ≤ (1 + (j:ℝ) * theta)⁻¹ := by positivity
  nlinarith

lemma passes_line (ht : 0 ≤ theta) (j : ℕ) (a b u v : ℝ) (huv : u + v = 1) : passes (u * a + v * b) theta j = u * passes a theta j + v * passes b theta j := by
  simp only [passes_eq ht]; linear_combination (-1 : ℝ) * huv

/-- The product of the chances to pass is convex in `pi`. -/
lemma passAll_convex (ht : 0 ≤ theta) (A : Finset ℕ) : ConvexOn ℝ (Ioo 0 1) fun pi => ∏ j ∈ A, passes pi theta j := by
  classical
  induction A using Finset.induction_on with
  | empty => simpa using convexOn_const (1:ℝ) (convex_Ioo 0 1)
  | insert j A hj ih =>
    simp only [Finset.prod_insert hj]
    have l : ConvexOn ℝ (Ioo 0 1) fun pi => passes pi theta j := ⟨convex_Ioo 0 1, fun a _ b _ u v _ _ huv => (passes_line ht j a b u v huv).le⟩
    refine ConvexOn.mul l ih (fun pi h => (passes_pos h.2 ht j).le) (fun pi h => Finset.prod_nonneg fun i _ => (passes_pos h.2 ht i).le) ?_
    refine AntitoneOn.monovaryOn ((passes_antitone ht j).antitoneOn _) fun a ha b hb hab => ?_
    exact Finset.prod_le_prod₀ (fun i _ => (passes_pos hb.2 ht i).le) fun i _ => passes_antitone ht i hab

/-- The log of the chance of a row. -/
noncomputable def logKnown (theta : ℝ) (r : Row) (pi : ℝ) : ℝ := log (known (passes pi theta) r)

lemma log_concave_of {f : ℝ → ℝ} (h : ConcaveOn ℝ (Ioo 0 1) f) (h0 : ∀ x ∈ Ioo (0:ℝ) 1, 0 < f x) : ConcaveOn ℝ (Ioo 0 1) fun x => log (f x) := by
  refine ⟨h.1, fun a ha b hb u v hu hv huv => ?_⟩
  have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (h0 a ha)) (mem_Ioi.2 (h0 b hb)) hu hv huv
  refine h1.trans (log_le_log ?_ (h.2 ha hb hu hv huv))
  exact (convex_Ioi (0:ℝ)) (mem_Ioi.2 (h0 a ha)) (mem_Ioi.2 (h0 b hb)) hu hv huv

lemma pass_log_concave (ht : 0 ≤ theta) (j : ℕ) : ConcaveOn ℝ (Ioo 0 1) fun pi => log (passes pi theta j) :=
  log_concave_of ⟨convex_Ioo 0 1, fun a _ b _ u v _ _ huv => (passes_line ht j a b u v huv).ge⟩ fun _ h => passes_pos h.2 ht j

lemma sum_concave (A : Finset ℕ) {f : ℕ → ℝ → ℝ} (h : ∀ j, ConcaveOn ℝ (Ioo 0 1) (f j)) : ConcaveOn ℝ (Ioo 0 1) fun pi => ∑ j ∈ A, f j pi := by
  classical
  induction A using Finset.induction_on with
  | empty => simpa using concaveOn_const (0:ℝ) (convex_Ioo 0 1)
  | insert j A hj ih => simp only [Finset.sum_insert hj]; exact (h j).add ih

lemma logKnown_eq (ht : 0 ≤ theta) {pi : ℝ} (h : pi ∈ Ioo (0:ℝ) 1) {r : Row} (hr : r.Legal) :
    logKnown theta r pi = ∑ j ∈ Finset.Ico r.e r.s, log (passes pi theta j) + log (if r.b = ⊤ then 1 else 1 - ∏ j ∈ Finset.Icc r.s r.b.toNat, passes pi theta j) := by
  have p := fun j => passes_pos h.2 ht j
  have k := known_pos p (fun j => passes_lt_one h.1 ht j) hr
  have q : 0 < ∏ j ∈ Finset.Ico r.e r.s, passes pi theta j := Finset.prod_pos fun j _ => p j
  unfold known at k
  rw [logKnown, known, log_mul q.ne' (right_ne_zero_of_mul k.ne'), log_prod fun j _ => (p j).ne']

lemma tail_concave (ht : 0 ≤ theta) {r : Row} (hr : r.Legal) : ConcaveOn ℝ (Ioo 0 1) fun pi => log (if r.b = ⊤ then 1 else 1 - ∏ j ∈ Finset.Icc r.s r.b.toNat, passes pi theta j) := by
  by_cases hb : r.b = ⊤
  · simpa [hb] using concaveOn_const (0:ℝ) (convex_Ioo 0 1)
  · simp only [hb, ite_false]
    refine log_concave_of ((concaveOn_const (1:ℝ) (convex_Ioo 0 1)).sub (passAll_convex ht _)) fun pi h => ?_
    have k := known_pos (fun j => passes_pos h.2 ht j) (fun j => passes_lt_one h.1 ht j) hr
    rw [known, ite_eq_right hb] at k
    exact pos_of_mul_pos_right k (Finset.prod_nonneg fun j _ => (passes_pos h.2 ht j).le)

lemma row_concave (ht : 0 ≤ theta) {r : Row} (hr : r.Legal) : ConcaveOn ℝ (Ioo 0 1) (logKnown theta r) :=
  ((sum_concave _ fun j => pass_log_concave ht j).add (tail_concave ht hr)).congr fun _ h => (logKnown_eq ht h hr).symm

lemma first_strict (theta : ℝ) : StrictConcaveOn ℝ (Ioo 0 1) fun pi => log (passes pi theta 0) := by
  refine ⟨convex_Ioo 0 1, fun a ha b hb hab u v hu hv huv => ?_⟩
  have h := strictConcaveOn_log_Ioi.2 (mem_Ioi.2 (sub_pos.2 ha.2)) (mem_Ioi.2 (sub_pos.2 hb.2)) (fun e => hab (by linarith)) hu hv huv
  have e : ∀ x, passes x theta 0 = 1 - x := fun x => by simp [passes]
  simp only [e, smul_eq_mul] at h ⊢
  rwa [show 1 - (u * a + v * b) = u * (1 - a) + v * (1 - b) by linear_combination (-1 : ℝ) * huv]

lemma row_strict (ht : 0 ≤ theta) {r : Row} (hr : r.Legal) (h0 : r.e = 0) (hs : r.StartsLate) : StrictConcaveOn ℝ (Ioo 0 1) (logKnown theta r) := by
  have e : Finset.Ico r.e r.s = insert 0 (Finset.Ico 1 r.s) := by unfold Row.StartsLate at hs; ext j; simp; omega
  refine (((first_strict theta).add_concaveOn (sum_concave (Finset.Ico 1 r.s) fun j => pass_log_concave ht j)).add_concaveOn (tail_concave ht hr)).congr fun pi h => ?_
  rw [logKnown_eq ht h hr, e, Finset.sum_insert (by simp)]; rfl

lemma logLik_known (hr : Late rows) (ht : 0 ≤ theta) {pi : ℝ} (h : pi ∈ Ioo (0:ℝ) 1) : logLik rows (betaGeo pi theta) = (rows.map fun r => r.n * logKnown theta r pi).sum := by
  unfold logLik logKnown
  rw [List.map_congr_left fun r m => by rw [betaGeo_trials, share_byTrials hr m (Finset.prod_pos fun j _ => passes_pos h.2 ht j).ne'] ]

lemma rows_concave (k : List Row) (ht : 0 ≤ theta) (hk : ∀ r ∈ k, r.Legal) : ConcaveOn ℝ (Ioo 0 1) fun pi => (k.map fun r => r.n * logKnown theta r pi).sum := by
  induction k with
  | nil => simpa using concaveOn_const (0:ℝ) (convex_Ioo 0 1)
  | cons r k ih =>
    simp only [List.map_cons, List.sum_cons]
    exact ((row_concave ht (hk r (by simp))).smul (hk r (by simp)).weight.le).add (ih fun q hq => hk q (by simp [hq]))

lemma rows_strict (k : List Row) (ht : 0 ≤ theta) (hk : ∀ r ∈ k, r.Legal) (h : ∃ r ∈ k, r.StartsLate ∧ r.e = 0) : StrictConcaveOn ℝ (Ioo 0 1) fun pi => (k.map fun r => r.n * logKnown theta r pi).sum := by
  induction k with
  | nil => simp at h
  | cons r k ih =>
    simp only [List.map_cons, List.sum_cons]
    have hr := hk r (by simp)
    have hk' : ∀ q ∈ k, q.Legal := fun q hq => hk q (by simp [hq])
    obtain ⟨q, m, hs, h0⟩ := h
    rcases List.mem_cons.1 m with rfl | m
    · refine StrictConcaveOn.add_concaveOn ⟨convex_Ioo 0 1, fun a ha b hb hab u v hu hv huv => ?_⟩ (rows_concave k ht hk')
      have := mul_lt_mul_of_pos_left ((row_strict ht hr h0 hs).2 ha hb hab hu hv huv) hr.weight
      simp only [smul_eq_mul] at this ⊢; linarith
    · exact ((row_concave ht hr).smul hr.weight.le).add_strictConcaveOn (ih hk' ⟨q, m, hs, h0⟩)

/-- **Theorem 8** of counts.rst, concave. If some unit seen from the start is known to have passed its first trial, the log-likelihood at a given `theta` is strictly concave in `pi`. -/
theorem betaGeo_concave_at_theta (hr : Late rows) (hp : ∃ r ∈ rows, r.StartsLate ∧ r.e = 0) (ht : 0 < theta) : StrictConcaveOn ℝ (Ioo 0 1) fun pi => logLik rows (betaGeo pi theta) :=
  (rows_strict rows ht.le hr.legal hp).congr fun _ h => (logLik_known hr ht.le h).symm

/-- **Theorem 8** of counts.rst. If some row ends too, exactly one `pi` is best at a given `theta`, and there is no other top. -/
theorem betaGeo_one_best_at_theta (hr : Late rows) (he : ∃ r ∈ rows, r.Ends) (hp : ∃ r ∈ rows, r.StartsLate ∧ r.e = 0) (ht : 0 < theta) :
    ∃ pi ∈ Ioo (0:ℝ) 1, (∀ q ∈ Ioo (0:ℝ) 1, q ≠ pi → lik rows (betaGeo q theta) < lik rows (betaGeo pi theta)) ∧ ∀ q, IsTopOf (fun q => logLik rows (betaGeo q theta)) (Ioo 0 1) q → q = pi := by
  have hc := betaGeo_concave_at_theta hr hp ht
  have law := fun {q : ℝ} (h : q ∈ Ioo (0:ℝ) 1) => betaGeo_law h.1 h.2 ht
  -- the likelihood is continuous on `[0, 1]` and 0 at both ends
  have cont : ContinuousOn (fun q => L rows (q, theta / (1 + theta))) (Icc 0 1) := by
    have h1 : 0 < 1 + theta := by positivity
    refine ContinuousOn.comp (g := L rows) (t := Square) (allKnown_continuous hr wide_continuous) (by fun_prop) fun q hq => ⟨hq, by positivity, ?_⟩
    show theta / (1 + theta) ≤ 1
    rw [div_le_one h1]; linarith
  obtain ⟨q, hq, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨0, by simp⟩ cont
  obtain ⟨r, m, e1⟩ := he
  obtain ⟨r', m', hs, h0⟩ := hp
  have at_ : ∀ q ∈ Ioo (0:ℝ) 1, L rows (q, theta / (1 + theta)) = lik rows (betaGeo q theta) := fun q h => L_member hr h.2 ht.le
  have half : (1 / 2 : ℝ) ∈ Ioo (0:ℝ) 1 := by constructor <;> norm_num
  have pos : 0 < L rows (q, theta / (1 + theta)) := by
    have := hmax (show (1 / 2 : ℝ) ∈ Icc (0:ℝ) 1 from ⟨half.1.le, half.2.le⟩)
    exact lt_of_lt_of_le (by simp only [at_ _ half]; exact (law half).lik_pos hr.legal) this
  have hq' : q ∈ Ioo (0:ℝ) 1 := by
    refine ⟨lt_of_le_of_ne hq.1 ?_, lt_of_le_of_ne hq.2 ?_⟩
    · rintro rfl; rw [L_zero hr m e1] at pos; exact lt_irrefl _ pos
    · rintro rfl; rw [L_one hr m' hs h0] at pos; exact lt_irrefl _ pos
  have best : Highest (fun q => logLik rows (betaGeo q theta)) (Ioo 0 1) q := ⟨hq', fun p hp => by
    show logLik rows (betaGeo p theta) ≤ logLik rows (betaGeo q theta)
    rw [← (law hp).log_lik hr.legal, ← (law hq').log_lik hr.legal]
    refine log_le_log ((law hp).lik_pos hr.legal) ?_
    rw [← at_ p hp, ← at_ q hq']; exact hmax ⟨hp.1.le, hp.2.le⟩⟩
  exact ⟨q, hq', fun p hp hne => lik_lt_of_log (law hp) (law hq') hr.legal (GeneralBest.highest_lt (f := fun q => logLik rows (betaGeo q theta)) hc best hp hne),
    fun p hp => GeneralBest.highest_unique hc (GeneralBest.highest_of_top hc.concaveOn hp) best⟩

end Surpyval.CountsBetaPeak

#print axioms Surpyval.CountsBetaPeak.betaGeo_concave_at_theta
#print axioms Surpyval.CountsBetaPeak.betaGeo_one_best_at_theta
