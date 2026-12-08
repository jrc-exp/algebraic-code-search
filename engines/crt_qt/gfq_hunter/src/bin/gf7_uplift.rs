/// Standalone 1-second Exhaustive P(GF(7)^k) Affine Uplift, Hyperplane Subcode & Shortening Engine!
/// Checks ALL (7^k - 1)/6 projective extension columns / hyperplanes + 2-col affine lifts + shortenings.

use std::fs::{self, File};
use std::io::Write;
use std::time::Instant;

const INV7: [u8; 7] = [0, 1, 4, 5, 2, 3, 6];

fn load_gf7_tables() -> Vec<Vec<u32>> {
    let mut lb = vec![vec![0u32; 20]; 101];
    let text = fs::read_to_string("codetables_gf7.json").expect("read codetables_gf7.json");
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            i += 1;
            let s = i;
            while bytes[i] != b'"' { i += 1; }
            let key = &text[s..i];
            i += 1;
            while i < bytes.len() && bytes[i] != b'[' { i += 1; }
            i += 1;
            let vs = i;
            while bytes[i] != b']' { i += 1; }
            let val = &text[vs..i];
            let mut kp = key.split(',');
            let n: usize = kp.next().unwrap().trim().parse().unwrap();
            let k: usize = kp.next().unwrap().trim().parse().unwrap();
            let mut vp = val.split(',');
            let lo: u32 = vp.next().unwrap().trim().parse().unwrap();
            if n <= 100 && k < 20 { lb[n][k] = lo; }
        }
        i += 1;
    }
    if let Ok(ftxt) = fs::read_to_string("external_floors_2026.txt") {
        for line in ftxt.lines() {
            let p: Vec<&str> = line.split_whitespace().collect();
            if p.len() == 4 && p[0] == "GF7" {
                if let (Ok(n), Ok(k), Ok(d)) = (p[1].parse::<usize>(), p[2].parse::<usize>(), p[3].parse::<u32>()) {
                    if n <= 100 && k < 20 && d > lb[n][k] { lb[n][k] = d; }
                }
            }
        }
    }
    lb
}

fn exact_d_and_ad(rows: &[Vec<u8>]) -> (u32, u64) {
    let k = rows.len();
    let n = rows[0].len();
    let mut min_d = n as u32 + 1;
    let mut cnt = 0u64;
    for lead in 0..k {
        let mut u = vec![0u8; k];
        u[lead] = 1;
        let mut cur = rows[lead].clone();
        loop {
            let mut w = 0u32;
            for &x in &cur { if x != 0 { w += 1; } }
            if w < min_d { min_d = w; cnt = 1; }
            else if w == min_d { cnt += 1; }
            let mut j = 0;
            while j < lead {
                u[j] += 1;
                for c in 0..n { cur[c] = (cur[c] + rows[j][c]) % 7; }
                if u[j] < 7 { break; }
                u[j] = 0;
                j += 1;
            }
            if j == lead { break; }
        }
    }
    (min_d, cnt * 6)
}

fn collect_low_wt(rows: &[Vec<u8>], d: u32, max_delta: usize) -> Vec<Vec<[u8; 10]>> {
    let k = rows.len();
    let n = rows[0].len();
    let w_max = d + max_delta as u32;
    let mut buckets = vec![Vec::new(); max_delta + 1];
    for lead in 0..k {
        let mut u = [0u8; 10];
        u[lead] = 1;
        let mut cur = rows[lead].clone();
        loop {
            let mut w = 0u32;
            for &x in &cur { if x != 0 { w += 1; } }
            if w >= d && w <= w_max {
                buckets[(w - d) as usize].push(u);
            }
            let mut j = 0;
            while j < lead {
                u[j] += 1;
                for c in 0..n { cur[c] = (cur[c] + rows[j][c]) % 7; }
                if u[j] < 7 { break; }
                u[j] = 0;
                j += 1;
            }
            if j == lead { break; }
        }
    }
    buckets
}

#[inline(always)]
fn dot7_nz(u: &[u8; 10], v: &[u8; 10], k: usize) -> bool {
    let mut acc = 0u32;
    for i in 0..k { acc += (u[i] as u32) * (v[i] as u32); }
    (acc % 7) != 0
}

fn export_json_txt(out_json: &str, recs: &[(usize, usize, u32, u64, u32, String, Vec<Vec<u8>>)]) {
    let mut f = File::create(out_json).unwrap();
    let mut ft = File::create(out_json.replace(".json", ".txt")).unwrap();
    writeln!(f, "[").unwrap();
    for (idx, (n, k, d, ad, prev_lb, prov, rows)) in recs.iter().enumerate() {
        writeln!(ft, "{} {} {} {}", n, k, d, ad).unwrap();
        writeln!(f, "  {{").unwrap();
        writeln!(f, "    \"n\": {}, \"k\": {}, \"d\": {}, \"A_d\": {}, \"prev_live\": {},", n, k, d, ad, prev_lb).unwrap();
        writeln!(f, "    \"provenance\": {:?},", prov).unwrap();
        writeln!(f, "    \"rows\": [").unwrap();
        for (ri, row) in rows.iter().enumerate() {
            let s: String = row.iter().map(|&x| (b'0' + x) as char).collect();
            writeln!(ft, "{}", s).unwrap();
            let comma = if ri + 1 < rows.len() { "," } else { "" };
            writeln!(f, "      \"{}\"{}", s, comma).unwrap();
        }
        writeln!(f, "    ]").unwrap();
        let comma = if idx + 1 < recs.len() { "," } else { "" };
        writeln!(f, "  }}{}", comma).unwrap();
    }
    writeln!(f, "]").unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let in_txt = args.get(1).map(|s| s.as_str()).unwrap_or("records_phase2_gf7_cpu.txt");
    let out_json = args.get(2).map(|s| s.as_str()).unwrap_or("records_phase2_gf7.json");
    let lb = load_gf7_tables();
    let txt = fs::read_to_string(in_txt).expect("read input txt");
    let mut lines = txt.lines().map(|l| l.trim()).filter(|l| !l.is_empty());

    let mut out_recs: Vec<(usize, usize, u32, u64, u32, String, Vec<Vec<u8>>)> = Vec::new();
    while let Some(hdr) = lines.next() {
        let p: Vec<usize> = hdr.split_whitespace().map(|s| s.parse().unwrap()).collect();
        let (n, k, d_in) = (p[0], p[1], p[2] as u32);
        let mut rows = Vec::with_capacity(k);
        for _ in 0..k {
            let s = lines.next().unwrap();
            rows.push(s.bytes().map(|b| b - b'0').collect::<Vec<u8>>());
        }
        let t0 = Instant::now();
        let (d, ad) = exact_d_and_ad(&rows);
        assert_eq!(d, d_in, "verified d mismatch");
        println!("=== GF(7) Uplift on [{}, {}, {}]_7 (A_d={}, floor={}) ===", n, k, d, ad, lb[n][k]);
        let buckets = collect_low_wt(&rows, d, 3);
        println!(
            "  Pool in {:.2}s: W[{}]={}, W[{}]={}, W[{}]={}, W[{}]={}",
            t0.elapsed().as_secs_f64(),
            d, buckets[0].len(), d + 1, buckets[1].len(), d + 2, buckets[2].len(), d + 3, buckets[3].len()
        );

        // 1. Exhaustive scan of ALL (7^k - 1)/6 projective vectors in P(GF(7)^k)!
        let t1 = Instant::now();
        let mut perfect: Vec<[u8; 10]> = Vec::new();
        let mut best_miss = u32::MAX;
        let w0 = &buckets[0];
        for lead in 0..k {
            let mut v = [0u8; 10];
            v[lead] = 1;
            loop {
                let mut misses = 0u32;
                let cap = best_miss.min(10);
                for u in w0 {
                    if !dot7_nz(u, &v, k) {
                        misses += 1;
                        if misses > cap { break; }
                    }
                }
                if misses == 0 {
                    perfect.push(v);
                    best_miss = 0;
                } else if misses < best_miss {
                    best_miss = misses;
                }
                let mut j = 0;
                while j < lead {
                    v[j] += 1;
                    if v[j] < 7 { break; }
                    v[j] = 0;
                    j += 1;
                }
                if j == lead { break; }
            }
        }
        println!(
            "  Exhaustive P(GF(7)^{}) scan done in {:.2}s: perfect_W{}_hitters={}, min_misses={}/{}",
            k, t1.elapsed().as_secs_f64(), d, perfect.len(), best_miss, w0.len()
        );

        // Test 1-col affine lift & codim-1 hyperplane subcode
        if !perfect.is_empty() {
            let mut best_ext = (u32::MAX, perfect[0]);
            let mut best_sub = (0u32, u32::MAX, perfect[0]);
            for &v in &perfect {
                let m1 = buckets[1].iter().filter(|u| !dot7_nz(u, &v, k)).count() as u32;
                if m1 < best_ext.0 { best_ext = (m1, v); }
                let mut d_sub = d + 1;
                let mut rm = m1;
                if m1 == 0 {
                    d_sub = d + 2;
                    let m2 = buckets[2].iter().filter(|u| !dot7_nz(u, &v, k)).count() as u32;
                    rm = m2;
                    if m2 == 0 { d_sub = d + 3; }
                }
                if d_sub > best_sub.0 || (d_sub == best_sub.0 && rm < best_sub.1) {
                    best_sub = (d_sub, rm, v);
                }
            }
            if n + 1 <= 100 && d + 1 > lb[n + 1][k] {
                let mut r1 = rows.clone();
                for i in 0..k { r1[i].push(best_ext.1[i]); }
                let (d1, ad1) = exact_d_and_ad(&r1);
                if d1 > lb[n + 1][k] {
                    println!("*** GF7 RECORD   *** [{:3}, {:2}, {:3}]_7 (A_d={:7}) | floor {:3} (+{}) | AffineLift1([{}, {}, {}]_7)",
                        n + 1, k, d1, ad1, lb[n + 1][k], d1 - lb[n + 1][k], n, k, d);
                    out_recs.push((n + 1, k, d1, ad1, lb[n + 1][k], format!("AffineLift1([{}, {}, {}]_7)", n, k, d), r1));
                }
            }
            println!("  Best hyperplane subcode achieves d >= {} (floor[{}, {}] = {})", best_sub.0, n, k - 1, lb[n][k - 1]);
            if best_sub.0 > lb[n][k - 1] {
                let v = best_sub.2;
                let piv = (0..k).find(|&i| v[i] != 0).unwrap();
                let inv_pv = INV7[v[piv] as usize];
                let mut sub_rows = Vec::with_capacity(k - 1);
                for j in 0..k {
                    if j == piv { continue; }
                    let coeff = ((v[j] as usize * inv_pv as usize) % 7) as u8;
                    let mut r = rows[j].clone();
                    if coeff != 0 {
                        let neg_c = (7 - coeff) % 7;
                        for c in 0..n { r[c] = (r[c] + neg_c * rows[piv][c]) % 7; }
                    }
                    sub_rows.push(r);
                }
                let (ds, ads) = exact_d_and_ad(&sub_rows);
                if ds > lb[n][k - 1] {
                    println!("*** GF7 RECORD   *** [{:3}, {:2}, {:3}]_7 (A_d={:7}) | floor {:3} (+{}) | HyperplaneSubcode([{}, {}, {}]_7)",
                        n, k - 1, ds, ads, lb[n][k - 1], ds - lb[n][k - 1], n, k, d);
                    out_recs.push((n, k - 1, ds, ads, lb[n][k - 1], format!("HyperplaneSubcode([{}, {}, {}]_7)", n, k, d), sub_rows));
                }
            }
            // Test 2-col affine lift!
            if n + 2 <= 100 && d + 2 > lb[n + 2][k] && perfect.len() >= 2 {
                let mp = perfect.len().min(256);
                'p2: for i in 0..mp {
                    let missed1: Vec<[u8; 10]> = buckets[1].iter().copied().filter(|u| !dot7_nz(u, &perfect[i], k)).collect();
                    for j in (i + 1)..mp {
                        if missed1.iter().all(|u| dot7_nz(u, &perfect[j], k)) {
                            let mut r2 = rows.clone();
                            for r in 0..k { r2[r].push(perfect[i][r]); r2[r].push(perfect[j][r]); }
                            let (d2, ad2) = exact_d_and_ad(&r2);
                            if d2 > lb[n + 2][k] {
                                println!("*** GF7 RECORD   *** [{:3}, {:2}, {:3}]_7 (A_d={:7}) | floor {:3} (+{}) | AffineLift2([{}, {}, {}]_7)",
                                    n + 2, k, d2, ad2, lb[n + 2][k], d2 - lb[n + 2][k], n, k, d);
                                out_recs.push((n + 2, k, d2, ad2, lb[n + 2][k], format!("AffineLift2([{}, {}, {}]_7)", n, k, d), r2));
                                break 'p2;
                            }
                        }
                    }
                }
            }
        }

        // 2. Test all n single-column shortenings [n-1, k-1, d']_7!
        let mut best_sh = (0u32, 0usize);
        for col in 0..n {
            let piv = match (0..k).find(|&r| rows[r][col] != 0) { Some(p) => p, None => continue };
            let inv_pv = INV7[rows[piv][col] as usize];
            let mut sh_rows = Vec::with_capacity(k - 1);
            for r in 0..k {
                if r == piv { continue; }
                let coeff = ((rows[r][col] as usize * inv_pv as usize) % 7) as u8;
                let neg_c = (7 - coeff) % 7;
                let mut nr = Vec::with_capacity(n - 1);
                for c in 0..n {
                    if c == col { continue; }
                    nr.push((rows[r][c] + neg_c * rows[piv][c]) % 7);
                }
                sh_rows.push(nr);
            }
            let (dsh, adsh) = exact_d_and_ad(&sh_rows);
            if dsh > best_sh.0 { best_sh = (dsh, col); }
            if dsh > lb[n - 1][k - 1] {
                println!("*** GF7 RECORD   *** [{:3}, {:2}, {:3}]_7 (A_d={:7}) | floor {:3} (+{}) | Shorten([{}, {}, {}]_7, col={})",
                    n - 1, k - 1, dsh, adsh, lb[n - 1][k - 1], dsh - lb[n - 1][k - 1], n, k, d, col);
                out_recs.push((n - 1, k - 1, dsh, adsh, lb[n - 1][k - 1], format!("Shorten([{}, {}, {}]_7, col={})", n, k, d, col), sh_rows));
                break;
            }
        }
        println!("  Best 1-col shortening [{}, {}]_7 achieves d = {} (floor = {})", n - 1, k - 1, best_sh.0, lb[n - 1][k - 1]);
    }

    if !out_recs.is_empty() {
        export_json_txt(out_json, &out_recs);
        println!("Saved {} NEW uplifted GF(7) records to {}!!", out_recs.len(), out_json);
    } else {
        println!("No additional GF(7) uplifts beyond base records.");
    }
}
