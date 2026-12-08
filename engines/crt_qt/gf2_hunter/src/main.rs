mod crt_qc;
mod gf2poly;
mod gpu_cuda;
mod index2;
mod phase2;
mod tables;
mod tail_opt;
mod two_gen_qc;
mod verifier;

use crt_qc::CrtQcContext;
use gf2poly::{factor_xm1, poly_deg, poly_from_exps, poly_mul};
use gpu_cuda::GpuEngine;
use index2::{generate_splits, run_index2_campaign, unique_factor_subsets};
use phase2::{export_records, load_existing_records, propagate_records, VerifiedCode};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;
use tables::CodeTables;
use two_gen_qc::run_two_gen_campaign;
use verifier::{build_qc_generator_matrix, exact_min_distance};

fn parse_tail_bits(strs: &[&str]) -> Vec<u32> {
    strs.iter()
        .map(|s| {
            let mut v = 0u32;
            for (i, ch) in s.bytes().enumerate() {
                if ch == b'1' {
                    v |= 1u32 << i;
                }
            }
            v
        })
        .collect()
}

fn verify_paper_codes() {
    println!("=== Verifying arXiv:2609.37056 Appendix A base codes ===");
    {
        let p1 = poly_from_exps(&[1, 0]);
        let p4 = poly_from_exps(&[4, 3, 2, 1, 0]);
        let p8a = poly_from_exps(&[8, 6, 5, 4, 3, 1, 0]);
        let p8b = poly_from_exps(&[8, 7, 5, 1, 0]);
        let h = poly_mul(poly_mul(p1, p4), poly_mul(p8a, p8b));
        let f2 = poly_from_exps(&[13, 11, 9, 6, 4, 3, 2, 1, 0]);
        let h_ext = poly_mul(p1, p4);
        let tail = parse_tail_bits(&["11111", "11111"]);
        let (rows, n) = build_qc_generator_matrix(85, h, &[1, f2], Some(h_ext), &tail);
        let (d, ad, _, _) = exact_min_distance(&rows, n);
        assert_eq!((d, ad), (66, 2720));
        println!("  [172, 21, 66] A_d=2720 OK");
    }
    {
        let p1 = poly_from_exps(&[1, 0]);
        let p3 = poly_from_exps(&[3, 2, 0]);
        let p6a = poly_from_exps(&[6, 5, 0]);
        let p6b = poly_from_exps(&[6, 5, 3, 2, 0]);
        let p6c = poly_from_exps(&[6, 5, 4, 2, 0]);
        let h = poly_mul(poly_mul(p1, p3), poly_mul(p6a, poly_mul(p6b, p6c)));
        let f2 = poly_from_exps(&[14, 13, 12, 9, 7, 5, 3, 2, 0]);
        let f3 = poly_from_exps(&[16, 14, 13, 10, 7, 1, 0]);
        let (rows, n) = build_qc_generator_matrix(63, h, &[1, f2, f3], None, &[]);
        let (d, ad, _, _) = exact_min_distance(&rows, n);
        assert_eq!((d, ad), (72, 2394));
        println!("  [189, 22, 72] A_d=2394 OK");
    }
}

fn print_summary(records: &HashMap<(usize, usize), VerifiedCode>, elapsed: f64) {
    println!("\n============================================================");
    println!(
        "GRAND TOTAL: {} NEW WORLD RECORD CELLS (beating BOTH codetables.de AND arXiv:2609.37056) in {:.1}s!",
        records.len(),
        elapsed
    );
    let mut keys: Vec<(usize, usize)> = records.keys().copied().collect();
    keys.sort_by_key(|&(n, k)| (k, n));
    let mut n_le_200 = 0usize;
    let mut plus2 = 0usize;
    for key in &keys {
        let r = &records[key];
        if r.n <= 200 {
            n_le_200 += 1;
        }
        if r.d >= r.prev_post + 2 {
            plus2 += 1;
        }
        println!(
            "  [{:3}, {:2}, {:3}] A_d={:6} | paper {:3} (+{}) | live {:3} (+{}) | {}",
            r.n,
            r.k,
            r.d,
            r.ad,
            r.prev_post,
            r.d - r.prev_post,
            r.prev_live,
            r.d - r.prev_live,
            r.provenance
        );
    }
    println!(
        "  (Including {} records with n <= 200 and {} records with +2 or better jumps!)",
        n_le_200, plus2
    );
}

/// Run RTX 5070 Ti GPU Simulated Annealing + Hill-Climbing campaign across high-value Index-L QC families!
fn run_gpu_index_l_campaign(
    gpu: &GpuEngine,
    tables: &CodeTables,
    records: &Mutex<HashMap<(usize, usize), VerifiedCode>>,
    out_json: &str,
    campaigns: &[(usize, usize, &[usize], usize, usize, u32, u32, usize)],
) {
    // campaign tuple: (m, l, ks, max_r_ext, max_tail, warps, steps_per_warp, max_subsets)
    let t0 = Instant::now();
    let mut prev_count = records.lock().unwrap().len();

    for &(m, l, ks, max_r_ext, max_tail, warps, steps, max_sub) in campaigns {
        let n0 = m * l;
        if n0 > 256 {
            continue;
        }
        let factors = factor_xm1(m);
        for &k in ks {
            if k >= m || k > 30 {
                continue;
            }
            let mut subsets = unique_factor_subsets(m, &factors, k);
            // Prioritize subsets with richer factorizations (more small factors for Construction X/XX, <= 6 core factors)
            subsets.sort_by_key(|sub| {
                let small_cnt = sub.iter().filter(|&&i| poly_deg(factors[i]) <= 5).count();
                let max_d = sub.iter().map(|&i| poly_deg(factors[i])).max().unwrap_or(0);
                std::cmp::Reverse((small_cnt.min(3), max_d))
            });
            subsets.truncate(max_sub);
            if subsets.is_empty() {
                continue;
            }

            let tk = Instant::now();
            let base_post = tables.post_lb[n0][k];
            let mut best_d_seen = 0u32;
            let mut total_hits = 0usize;
            let mut total_lifted = 0usize;
            let mut total_aborted = 0usize;
            let mut ctx_ran = 0usize;

            for sub in &subsets {
                let sub_polys: Vec<u128> = sub.iter().map(|&i| factors[i]).collect();
                if sub_polys.iter().any(|&p| poly_deg(p) > 16) {
                    continue;
                }
                let mut splits = generate_splits(&sub_polys, max_r_ext);
                // Keep splits with core_count in 1..=6 (GPU kernel limit) and k_core <= 29 (<= 1 GB w_log in GDDR7)
                splits.retain(|(_, co)| {
                    let kc: usize = co.iter().map(|&p| poly_deg(p) as usize).sum();
                    !co.is_empty() && co.len() <= 6 && kc <= 29
                });
                // Diverse split selection: ALWAYS include pure r_ext=0 (up to k<=29) PLUS high/med/low Construction X!
                let mut chosen: Vec<(Vec<u128>, Vec<u128>)> = Vec::new();
                for target_r in [0usize, 4, 3, 2, 1] {
                    if let Some(sp) = splits.iter().find(|(ex, _)| {
                        ex.iter().map(|&p| poly_deg(p) as usize).sum::<usize>() == target_r
                    }) {
                        chosen.push(sp.clone());
                        if chosen.len() >= 4 {
                            break;
                        }
                    }
                }
                if chosen.is_empty() && !splits.is_empty() {
                    chosen.push(splits[0].clone());
                }
                for (ex, co) in chosen {
                    let ctx = CrtQcContext::new(m, &ex, &co);
                    let t_ctx = Instant::now();
                    let (bd, hits, lifted, aborted) =
                        gpu.search_index_l_gpu(&ctx, l, warps, steps, max_tail, tables, records);
                    if bd > best_d_seen {
                        best_d_seen = bd;
                    }
                    total_hits += hits;
                    total_lifted += lifted;
                    total_aborted += aborted;
                    ctx_ran += 1;
                    let _ = t_ctx;
                }
            }

            let cur_count = records.lock().unwrap().len();
            if cur_count > prev_count {
                let map = records.lock().unwrap();
                export_records(out_json, &map);
                prev_count = cur_count;
            }
            println!(
                "  [GPU L={}] m={:3} (n0={:3}) k={:2} | target>{:2} best_d_sub={:2} hits={:4} ext_ok={:5} ext_ab={:5} ctx={:2} | {:.2}s | records={}",
                l,
                m,
                n0,
                k,
                base_post,
                best_d_seen,
                total_hits,
                total_lifted,
                total_aborted,
                ctx_ran,
                tk.elapsed().as_secs_f64(),
                cur_count
            );
            use std::io::Write;
            let _ = std::io::stdout().flush();
        }
    }
    println!(
        "=== GPU Index-L campaign finished in {:.1}s (total records: {}) ===",
        t0.elapsed().as_secs_f64(),
        records.lock().unwrap().len()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("bench");

    let t0 = Instant::now();
    #[cfg(target_arch = "x86_64")]
    println!(
        "CPU SIMD: AVX-512F={}, AVX-512BW={}, AVX2={}, Threads={}",
        std::is_x86_feature_detected!("avx512f"),
        std::is_x86_feature_detected!("avx512bw"),
        std::is_x86_feature_detected!("avx2"),
        std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1)
    );

    verify_paper_codes();

    let tables_path = if std::path::Path::new("codetables_gf2.json").exists() {
        "codetables_gf2.json"
    } else {
        "../codetables_gf2.json"
    };
    let out_json_owned = if let Some(custom) = args.get(2) {
        custom.clone()
    } else if std::path::Path::new("codetables_gf2.json").exists() {
        "records_verified.json".to_string()
    } else {
        "../records_verified.json".to_string()
    };
    let out_json = out_json_owned.as_str();
    let out_txt = out_json.replace(".json", ".txt");

    let tables = CodeTables::load(tables_path);
    let records: Mutex<HashMap<(usize, usize), VerifiedCode>> = Mutex::new(HashMap::new());

    if mode != "bench" && mode != "speed-bench" && mode != "merge-propagate" {
        let loaded = load_existing_records(&out_txt, &tables, &records);
        if loaded > 0 {
            println!("Loaded {} existing verified records from {}", loaded, out_txt);
        }
    }

    match mode {
        "speed-bench" => {
            // Apples-to-apples speed benchmark against arXiv:2609.37056 (H100 GPU, 3-4 hrs per target):
            // 1. CPU (9800X3D AVX-512): exhaustive m=85 k=20 and m=85 k=21
            let t_c20 = Instant::now();
            run_index2_campaign(&tables, &records, out_json, &[85], 20..=20, 5, 16, 0);
            let dt_c20 = t_c20.elapsed().as_secs_f64();
            let t_c21 = Instant::now();
            run_index2_campaign(&tables, &records, out_json, &[85], 21..=21, 5, 16, 0);
            let dt_c21 = t_c21.elapsed().as_secs_f64();
            println!(
                "SPEED-BENCH CPU (9800X3D AVX-512): m=85 k=20 exhaustive in {:.4}s | m=85 k=21 exhaustive in {:.4}s",
                dt_c20, dt_c21
            );
            // 2. GPU (RTX 5070 Ti): 4096 warps x 1500 steps = 6.144M exact code evaluations on m=63 l=3 k=22!
            let gpu = GpuEngine::init().expect("GPU init failed");
            let factors63 = factor_xm1(63);
            let subs63 = unique_factor_subsets(63, &factors63, 22);
            let sub_polys: Vec<u128> = subs63[0].iter().map(|&i| factors63[i]).collect();
            let ctx_pure = CrtQcContext::new(63, &[], &sub_polys);
            let t_gpu = Instant::now();
            let (bd, hits, _, _) = gpu.search_index_l_gpu(&ctx_pure, 3, 4096, 1500, 0, &tables, &records);
            let dt_gpu = t_gpu.elapsed().as_secs_f64();
            let total_evals = 4096.0 * 1500.0;
            println!(
                "SPEED-BENCH GPU (RTX 5070 Ti): m=63 l=3 k=22 pure ({:.2}M exact code evals) in {:.3}s = {:.2}M codes/sec (best_d={}, hits={})",
                total_evals / 1e6,
                dt_gpu,
                (total_evals / dt_gpu) / 1e6,
                bd,
                hits
            );
        }
        "merge-propagate" => {
            // Load ALL records_*.txt files passed in args[2..] (or defaults)
            let files: Vec<String> = if args.len() > 2 {
                args[2..].to_vec()
            } else {
                vec![
                    "records_baseline_18.txt".to_string(),
                    "records_verified.txt".to_string(),
                    "records_track1.txt".to_string(),
                    "records_track2.txt".to_string(),
                ]
            };
            let mut total_l = 0usize;
            for f in &files {
                let c = load_existing_records(f, &tables, &records);
                if c > 0 {
                    println!("Loaded {} records from {}", c, f);
                    total_l += c;
                }
            }
            println!("Total unique merged before propagation: {} (loaded entries: {})", records.lock().unwrap().len(), total_l);
            propagate_records(&tables, &records);
            let map = records.lock().unwrap();
            export_records("records_verified.json", &map);
            print_summary(&map, t0.elapsed().as_secs_f64());
        }
        "bench" => {
            run_index2_campaign(&tables, &records, out_json, &[105], 19..=22, 7, 20, 0);
            run_index2_campaign(&tables, &records, out_json, &[93], 21..=21, 7, 20, 0);
            propagate_records(&tables, &records);
            let map = records.lock().unwrap();
            export_records(out_json, &map);
            print_summary(&map, t0.elapsed().as_secs_f64());
        }
        "gpu-test" => {
            let gpu = GpuEngine::init().expect("GPU init failed");
            // Quick 15-second test on m=63 l=3 (arXiv:2609.37056's [189,22,72] turf!) & m=45 l=4!
            let test_camp: &[(usize, usize, &[usize], usize, usize, u32, u32, usize)] = &[
                (63, 3, &[21, 22], 5, 14, 2048, 1200, 4),
                (45, 4, &[20, 21], 5, 14, 2048, 1200, 4),
            ];
            run_gpu_index_l_campaign(&gpu, &tables, &records, out_json, test_camp);
            propagate_records(&tables, &records);
            let map = records.lock().unwrap();
            export_records(out_json, &map);
            print_summary(&map, t0.elapsed().as_secs_f64());
        }
        "index2-all" => {
            let rich_m: Vec<usize> = vec![
                105, 93, 91, 89, 85, 117, 127, 73, 119, 77, 75, 65, 63, 51, 45,
                95, 99, 103, 111, 115, 121, 123, 125, 87, 81, 79, 69, 67, 57, 55, 49, 43, 41,
                101, 107, 109, 113, 97, 83, 71, 61, 59, 53, 47,
            ];
            run_index2_campaign(&tables, &records, out_json, &rich_m, 14..=24, 7, 22, 1500);
            let vcache_m: Vec<usize> = vec![105, 117, 127, 93, 91, 85, 89, 73, 65, 63, 119];
            run_index2_campaign(&tables, &records, out_json, &vcache_m, 25..=26, 8, 22, 2000);
            propagate_records(&tables, &records);
            let map = records.lock().unwrap();
            export_records(out_json, &map);
            print_summary(&map, t0.elapsed().as_secs_f64());
        }
        "gpu-hunt" => {
            let gpu = GpuEngine::init().expect("GPU init failed");
            // HIGH-ROI Persistent-State RTX 5070 Ti GPU Index-3..7 Hunt!
            // Focuses on PURE QC (r_ext=0) + TIGHT r_ext <= 2 across ALL 24 wide-open high-gap families!
            let campaigns: &[(usize, usize, &[usize], usize, usize, u32, u32, usize)] = &[
                // === TIER 1: High-gap n = 200..256 Powerhouses (gap = 8..14!) ===
                (51, 4, &[16, 17, 18, 19, 20, 21, 22, 23], 2, 14, 4096, 3500, 6),
                (73, 3, &[18, 19], 2, 14, 4096, 4000, 6),
                (31, 7, &[16, 17, 18, 19, 20, 21, 22], 2, 14, 4096, 3500, 6),
                (45, 5, &[18, 19, 20, 21, 22, 23], 2, 14, 4096, 3500, 6),
                (35, 6, &[18, 19, 20, 21, 22, 23], 2, 14, 4096, 3500, 6),
                (63, 4, &[18, 19, 20, 21, 22, 23], 2, 4, 4096, 3500, 6),
                (85, 3, &[16, 17, 20, 21], 2, 1, 4096, 4000, 6),
                (51, 5, &[16, 17, 18, 19, 20, 21, 22], 2, 1, 4096, 3500, 6),
                (35, 7, &[18, 19, 20, 21, 22], 2, 11, 4096, 3500, 6),
                (75, 3, &[16, 17, 20, 21, 22], 2, 14, 4096, 3500, 6),
                (77, 3, &[16, 17, 20, 21], 2, 14, 4096, 3500, 6),
                (39, 6, &[16, 17, 18, 19, 20, 21, 22], 2, 14, 4096, 3500, 6),
                (33, 7, &[16, 17, 18, 19, 20, 21, 22], 2, 14, 4096, 3500, 6),
                // === TIER 2: Direct Assault on n <= 200 plateaus! ===
                (65, 3, &[16, 17, 20, 21], 2, 14, 4096, 3500, 6),
                (51, 3, &[16, 17, 18, 19, 20, 21, 22], 2, 14, 4096, 3500, 6),
                (45, 4, &[17, 18, 19, 20, 21, 22, 23], 2, 14, 4096, 3500, 6),
                (35, 5, &[17, 18, 19, 20, 21, 22, 23], 2, 14, 4096, 3500, 6),
                (31, 6, &[16, 17, 18, 19, 20, 21, 22], 2, 14, 4096, 3500, 6),
                (31, 5, &[16, 17, 18, 19, 20, 21], 2, 14, 4096, 3500, 6),
                (39, 5, &[16, 17, 18, 19, 20, 21, 22], 2, 14, 4096, 3500, 6),
                (33, 6, &[16, 17, 18, 19, 20, 21, 22], 2, 14, 4096, 3500, 6),
                (57, 3, &[18, 19, 20, 21], 2, 14, 4096, 3500, 6),
                (55, 3, &[20, 21], 2, 14, 4096, 3500, 6),
                (63, 3, &[18, 19, 20, 21, 22, 23], 2, 14, 4096, 3500, 6),
            ];
            run_gpu_index_l_campaign(&gpu, &tables, &records, out_json, campaigns);
            propagate_records(&tables, &records);
            let map = records.lock().unwrap();
            export_records(out_json, &map);
            print_summary(&map, t0.elapsed().as_secs_f64());
        }
        "two-gen" => {
            run_two_gen_campaign(&tables, &records, out_json);
            let map = records.lock().unwrap();
            print_summary(&map, t0.elapsed().as_secs_f64());
        }
        "gpu-hunt-v2" => {
            let gpu = GpuEngine::init().expect("GPU init failed");
            // Deep overnight second-pass GPU assault: higher warps/steps + r_ext <= 3 + k = 24 on top families!
            let campaigns: &[(usize, usize, &[usize], usize, usize, u32, u32, usize)] = &[
                // Prime n <= 200 targets where m=45 l=4 ALREADY struck gold!
                (45, 4, &[21, 22, 23, 24], 3, 14, 4096, 6000, 10),
                (63, 3, &[20, 21, 22, 23, 24], 3, 14, 4096, 6000, 10),
                (51, 3, &[20, 21, 22, 23], 3, 14, 4096, 6000, 10),
                (65, 3, &[20, 21, 22, 23], 3, 14, 4096, 6000, 10),
                (35, 5, &[20, 21, 22, 23], 3, 14, 4096, 6000, 10),
                // Prime n = 201..256 huge-gap targets!
                (51, 4, &[20, 21, 22, 23, 24], 3, 14, 4096, 6000, 10),
                (63, 4, &[20, 21, 22, 23, 24], 3, 4, 4096, 6000, 10),
                (45, 5, &[20, 21, 22, 23, 24], 3, 14, 4096, 6000, 10),
                (73, 3, &[18, 19, 20, 21], 3, 14, 4096, 6000, 10),
                (85, 3, &[20, 21, 22, 23, 24], 3, 1, 4096, 6000, 10),
                (35, 6, &[20, 21, 22, 23], 3, 14, 4096, 6000, 10),
                (31, 7, &[20, 21, 22, 23], 3, 14, 4096, 6000, 10),
                (75, 3, &[20, 21, 22, 23], 3, 14, 4096, 6000, 10),
            ];
            run_gpu_index_l_campaign(&gpu, &tables, &records, out_json, campaigns);
            propagate_records(&tables, &records);
            let map = records.lock().unwrap();
            export_records(out_json, &map);
            print_summary(&map, t0.elapsed().as_secs_f64());
        }
        "phase2-cpu" => {
            // 12-thread L3-resident Exhaustive Index-2 GF(2) k=25..=26 over remaining rich odd moduli!
            let p2_m: Vec<usize> = vec![63, 73, 85, 89, 91, 93, 117, 119, 127, 105];
            run_index2_campaign(&tables, &records, out_json, &p2_m, 25..=26, 7, 22, 6000);
            propagate_records(&tables, &records);
            let map = records.lock().unwrap();
            export_records(out_json, &map);
            print_summary(&map, t0.elapsed().as_secs_f64());
        }
        "phase2-gpu" => {
            let gpu = GpuEngine::init().expect("GPU init failed");
            // Track #1: Uncontested High-k GF(2) Frontier (k = 25..=30) on RTX 5070 Ti (16 GB GDDR7)!
            let campaigns: &[(usize, usize, &[usize], usize, usize, u32, u32, usize)] = &[
                // k = 25..26 higher-index GPU (m*l <= 256, L2/GDDR7-resident, huge speed!)
                (45, 4, &[24, 25, 26], 3, 14, 4096, 5000, 10),
                (51, 4, &[24, 25, 26], 3, 14, 4096, 5000, 10),
                (63, 3, &[24, 25, 26], 3, 14, 4096, 5000, 10),
                (63, 4, &[24, 25, 26], 2, 4, 4096, 5000, 10),
                (45, 5, &[24, 25, 26], 3, 14, 4096, 5000, 10),
                (73, 3, &[25, 26, 27], 2, 14, 4096, 4000, 8),
                (85, 3, &[25, 26, 27], 2, 1, 4096, 4000, 8),
                (35, 6, &[24, 25, 26], 3, 14, 4096, 4000, 8),
                (31, 7, &[24, 25, 26], 3, 14, 4096, 4000, 8),
                // k = 27..30 GDDR7 Frontier (128 MB - 1 GB tables!)
                (105, 2, &[27, 28, 29, 30], 4, 14, 2048, 3000, 8),
                (93, 2, &[27, 28, 29], 4, 16, 2048, 3000, 8),
                (91, 2, &[27, 28, 29], 4, 16, 2048, 3000, 8),
                (85, 2, &[27, 28, 29, 30], 4, 16, 2048, 3000, 8),
                (117, 2, &[27, 28, 29], 4, 14, 2048, 3000, 8),
                (127, 2, &[27, 28, 29], 4, 2, 2048, 3000, 8),
                (63, 3, &[27, 28], 3, 14, 2048, 3000, 8),
                (51, 4, &[27, 28], 3, 14, 2048, 3000, 8),
                (45, 4, &[27, 28], 3, 14, 2048, 3000, 8),
            ];
            run_gpu_index_l_campaign(&gpu, &tables, &records, out_json, campaigns);
            propagate_records(&tables, &records);
            let map = records.lock().unwrap();
            export_records(out_json, &map);
            print_summary(&map, t0.elapsed().as_secs_f64());
        }
        "propagate" => {
            propagate_records(&tables, &records);
            let map = records.lock().unwrap();
            export_records(out_json, &map);
            print_summary(&map, t0.elapsed().as_secs_f64());
        }
        _ => {
            eprintln!("Unknown mode: {} (use bench | gpu-test | index2-all | gpu-hunt | propagate)", mode);
        }
    }
}
