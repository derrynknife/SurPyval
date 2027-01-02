import SurpyvalProofs.UnitsFar

/-!
# Short names for the checks of `CountStripsA.lean` to `CountStripsD.lean`

Each is `dyadic_interval` after the names are unfolded. `SurpyvalProofs.lean` imports neither this file nor those.
-/

open Real Set

namespace Surpyval

set_option hygiene false in
/-- An inequality between numbers, by interval arithmetic. -/
macro "at_mid" : tactic => `(tactic|
  (simp only [lineSlope, rateSlopeOn, units1, onStrip, cutOne]
   dyadic_interval [prec := 60]))

set_option hygiene false in
/-- One for all shapes of a strip. -/
macro "on_all" : tactic => `(tactic|
  (intro b hb
   simp only [lineBend, rateSlopeMoves, units2, onStrip, cutOne, cutTwo]
   dyadic_interval [prec := 60]))

set_option hygiene false in
/-- One for all of a band. -/
macro "on_band" : tactic => `(tactic|
  (intro b hb u hu
   simp only [lineBend, rateSlopeMoves, units2, onStrip, cutOne, cutTwo]
   dyadic_interval [prec := 60]))

set_option hygiene false in
/-- That the steep form applies, on a strip and on a band. -/
macro "steep_mid" : tactic => `(tactic|
  (refine ⟨by norm_num, by norm_num, by norm_num, ?_, ?_⟩ <;> simp only [onStrip] <;> dyadic_interval [prec := 60]))

set_option hygiene false in
macro "steep_all" : tactic => `(tactic|
  (refine ⟨by linarith [hb.1], by norm_num, by norm_num, ?_, ?_⟩ <;> simp only [onStrip] <;> dyadic_interval [prec := 60]))

set_option hygiene false in
macro "near_num" : tactic => `(tactic|
  (simp only [nearSlope, nearRate, nears1, onStrip, cutOne]
   dyadic_interval [prec := 60]))

set_option hygiene false in
macro "near_all" : tactic => `(tactic|
  (simp only [nearBend, nearMoves, nearBends, nears2, onStrip, cutOne, cutTwo]
   dyadic_interval [prec := 60]))

set_option hygiene false in
macro "band_num" : tactic => `(tactic|
  (simp only [lineBend, rateSlopeMoves, rateBends, units2, onStrip, cutOne, cutTwo]
   dyadic_interval [prec := 60]))

end Surpyval
