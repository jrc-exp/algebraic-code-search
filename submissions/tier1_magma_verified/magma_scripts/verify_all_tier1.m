// Master Official Magma V2.30-1 Verification Script — All 337 Tier-1 Records (GF(2)-GF(9))
// Author: Joseph Ryan Crawford (Independent Researcher, joseph.r.crawford@gmail.com)
// NOTE: For the online Magma calculator (120s limit), run the per-field scripts in magma_scripts/.

total_passed := 0;
load "verify_tier1_gf2.m";
total_passed +:= passed;
load "verify_tier1_gf3.m";
total_passed +:= passed;
load "verify_tier1_gf4.m";
total_passed +:= passed;
load "verify_tier1_gf5.m";
total_passed +:= passed;
load "verify_tier1_gf7.m";
total_passed +:= passed;
load "verify_tier1_gf8.m";
total_passed +:= passed;
load "verify_tier1_gf9.m";
total_passed +:= passed;
printf "\nGRAND TOTAL VERIFIED: %o / 337 TIER-1 CODES PASS!\n", total_passed;
