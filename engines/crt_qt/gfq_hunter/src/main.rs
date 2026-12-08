mod gf3_gpu;
mod gf3_search;
mod gf3_uplift;
mod gf3poly;
mod gf4_crt;
mod gf4_gpu;
mod gf4_search;
mod gf4_tail;
mod gf4_verifier;
mod gf4poly;
mod gf5_search;
mod qecc_search;
mod tables;

use gf3_gpu::run_gf3_gpu_phase2;
use gf3_search::{merge_propagate3, run_gf3_campaign, run_gf3_campaign_lam, run_gf3_phase2_negacyclic_cpu, VerifiedCode3};
use gf3_uplift::run_gf3_uplift;
use gf4_gpu::{run_gf4_gpu_campaign, run_gf4_gpu_phase2, run_gf4_qtw_blitz};
use gf4_search::{merge_propagate4, run_gf4_campaign, run_gf4_campaign_lam, VerifiedCode4};
use gf5_search::{run_gf5_campaign, run_gf5_phase2_qt_cpu};
use qecc_search::{run_qecc_campaign, VerifiedQecc};
use std::collections::HashMap;
use std::sync::Mutex;
use tables::GenericTables;

fn resolve(name: &str) -> String {
    if std::path::Path::new(name).exists() {
        name.to_string()
    } else if std::path::Path::new(&format!("../{}", name)).exists() {
        format!("../{}", name)
    } else {
        name.to_string()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("gf4");

    match mode {
        "gf4" => {
            let tables = GenericTables::load(&resolve("codetables_gf4.json"), 256, 30);
            let records: Mutex<HashMap<(usize, usize), VerifiedCode4>> = Mutex::new(HashMap::new());
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("records_gf4_verified.json");
            run_gf4_campaign(&tables, &records, out);
        }
        "gf4-qt" => {
            let tables = GenericTables::load(&resolve("codetables_gf4.json"), 256, 30);
            let records: Mutex<HashMap<(usize, usize), VerifiedCode4>> = Mutex::new(HashMap::new());
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("records_gf4_qt.json");
            run_gf4_campaign_lam(&tables, &records, out, 2);
        }
        "gf4-gpu" => {
            let tables = GenericTables::load(&resolve("codetables_gf4.json"), 256, 30);
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("records_gf4_gpu.json");
            run_gf4_gpu_campaign(&tables, out);
        }
        "gf4-merge-propagate" => {
            let tables = GenericTables::load(&resolve("codetables_gf4.json"), 256, 30);
            let default_files = vec![
                "records_gf4_verified.txt".to_string(),
                "records_gf4_qt.txt".to_string(),
                "records_gf4_gpu.txt".to_string(),
            ];
            let files: Vec<String> = if args.len() > 2 { args[2..].to_vec() } else { default_files };
            let refs: Vec<&str> = files.iter().map(|s| s.as_str()).collect();
            merge_propagate4(&tables, &refs, "records_gf4_verified.json");
        }
        "gf3" => {
            let tables = GenericTables::load(&resolve("codetables_gf3.json"), 243, 30);
            let records: Mutex<HashMap<(usize, usize), VerifiedCode3>> = Mutex::new(HashMap::new());
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("records_gf3_verified.json");
            run_gf3_campaign(&tables, &records, out);
        }
        "gf3-qt" => {
            let tables = GenericTables::load(&resolve("codetables_gf3.json"), 243, 30);
            let records: Mutex<HashMap<(usize, usize), VerifiedCode3>> = Mutex::new(HashMap::new());
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("records_gf3_qt.json");
            run_gf3_campaign_lam(&tables, &records, out, 2);
        }
        "gf3-merge-propagate" => {
            let tables = GenericTables::load(&resolve("codetables_gf3.json"), 243, 30);
            let default_files = vec![
                "records_gf3_verified.txt".to_string(),
                "records_gf3_qt.txt".to_string(),
            ];
            let files: Vec<String> = if args.len() > 2 { args[2..].to_vec() } else { default_files };
            let refs: Vec<&str> = files.iter().map(|s| s.as_str()).collect();
            merge_propagate3(&tables, &refs, "records_gf3_verified.json");
        }
        "gf5" => {
            let tables = GenericTables::load(&resolve("codetables_gf5.json"), 130, 25);
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("records_gf5_verified.json");
            run_gf5_campaign(&tables, out);
        }
        "phase2-gf3-neg" => {
            let tables = GenericTables::load(&resolve("codetables_gf3.json"), 243, 30);
            let records: Mutex<HashMap<(usize, usize), VerifiedCode3>> = Mutex::new(HashMap::new());
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("records_phase2_gf3_cpu.json");
            run_gf3_phase2_negacyclic_cpu(&tables, &records, out);
        }
        "phase2-gf3-gpu" => {
            let tables = GenericTables::load(&resolve("codetables_gf3.json"), 243, 30);
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("records_phase2_gf3.json");
            run_gf3_gpu_phase2(&tables, out);
        }
        "phase2-gf4-qtw" => {
            let tables4 = GenericTables::load(&resolve("codetables_gf4.json"), 256, 30);
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("records_phase2_gf4.json");
            run_gf4_qtw_blitz(&tables4, out);
        }
        "gf3-uplift" => {
            let tables = GenericTables::load(&resolve("codetables_gf3.json"), 243, 30);
            let inp = args.get(2).map(|s| s.as_str()).unwrap_or("records_phase2_gf3_banked.txt");
            let out = args.get(3).map(|s| s.as_str()).unwrap_or("records_phase2_gf3.json");
            run_gf3_uplift(&tables, inp, out);
        }
        "phase2-gf4-gpu" => {
            let tables = GenericTables::load(&resolve("codetables_gf4.json"), 256, 30);
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("records_phase2_gf4.json");
            run_gf4_gpu_phase2(&tables, out);
        }
        "phase2-gf5-qt" => {
            let tables = GenericTables::load(&resolve("codetables_gf5.json"), 130, 25);
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("records_phase2_gf5_cpu.json");
            run_gf5_phase2_qt_cpu(&tables, out);
        }
        "qecc" => {
            let tables = GenericTables::load(&resolve("codetables_qecc.json"), 256, 40);
            let records: Mutex<HashMap<(usize, usize), VerifiedQecc>> = Mutex::new(HashMap::new());
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("records_qecc_verified.json");
            run_qecc_campaign(&tables, &records, out);
        }
        _ => {
            eprintln!("Unknown mode: {} (use gf4 | gf4-qt | gf4-gpu | gf4-merge-propagate | gf3 | gf3-qt | gf3-merge-propagate | gf5 | qecc)", mode);
        }
    }
}
