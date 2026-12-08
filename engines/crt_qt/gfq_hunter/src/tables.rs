/// Generic loader for codetables.de JSON snapshots (GF(3), GF(4), QECC).

use std::fs;

pub struct GenericTables {
    pub live_lb: Vec<Vec<u32>>,
    pub live_ub: Vec<Vec<u32>>,
    pub max_n: usize,
    pub max_k: usize,
}

impl GenericTables {
    pub fn load(path: &str, max_n: usize, max_k: usize) -> Self {
        let mut live_lb = vec![vec![0u32; max_k + 1]; max_n + 1];
        let mut live_ub = vec![vec![0u32; max_k + 1]; max_n + 1];

        let text = fs::read_to_string(path).expect("failed to read codetables json");
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                i += 1;
                let start = i;
                while bytes[i] != b'"' {
                    i += 1;
                }
                let key = &text[start..i];
                i += 1;
                while i < bytes.len() && bytes[i] != b'[' {
                    i += 1;
                }
                i += 1;
                let vstart = i;
                while bytes[i] != b']' {
                    i += 1;
                }
                let val = &text[vstart..i];
                let mut kp = key.split(',');
                let n: usize = kp.next().unwrap().trim().parse().unwrap();
                let k: usize = kp.next().unwrap().trim().parse().unwrap();
                let mut vp = val.split(',');
                let lo: u32 = vp.next().unwrap().trim().parse().unwrap();
                let hi: u32 = vp.next().unwrap().trim().parse().unwrap();
                if n <= max_n && k <= max_k {
                    live_lb[n][k] = lo;
                    live_ub[n][k] = hi;
                }
            }
            i += 1;
        }
        // Also raise floor from external_floors_2026.txt if present
        let field_tag = if path.contains("gf3") {
            Some("GF3")
        } else if path.contains("gf4") {
            Some("GF4")
        } else if path.contains("gf5") {
            Some("GF5")
        } else if path.contains("gf7") {
            Some("GF7")
        } else if path.contains("gf8") {
            Some("GF8")
        } else if path.contains("gf9") {
            Some("GF9")
        } else {
            None
        };
        if let Some(tag) = field_tag {
            for floor_path in &["external_floors_2026.txt", "../external_floors_2026.txt"] {
                if let Ok(ftxt) = fs::read_to_string(floor_path) {
                    let mut raised = 0usize;
                    for line in ftxt.lines() {
                        let parts: Vec<&str> = line.split_whitespace().collect();
                        if parts.len() == 4 && parts[0] == tag {
                            if let (Ok(n), Ok(k), Ok(d)) = (
                                parts[1].parse::<usize>(),
                                parts[2].parse::<usize>(),
                                parts[3].parse::<u32>(),
                            ) {
                                if n <= max_n && k <= max_k && d > live_lb[n][k] {
                                    live_lb[n][k] = d;
                                    raised += 1;
                                }
                            }
                        }
                    }
                    if raised > 0 {
                        println!("[Tables] Raised {} {} floor cells from {}", raised, tag, floor_path);
                    }
                    break;
                }
            }
            // Also raise floor from uplift, abelian, chain, and Wave-1 record JSONs (never touching phase2 out_json!)
            let q_low = tag.to_lowercase(); // "gf3", "gf4", ...
            let extra_files = [
                format!("records_uplift_{}.json", q_low),
                format!("records_abelian_{}.json", q_low),
                format!("records_chain_{}.json", q_low),
                format!("records_derived_{}.json", q_low),
                format!("records_{}_verified.json", q_low),
                format!("records_{}_gpu.json", q_low),
                format!("records_{}_qt.json", q_low),
            ];
            for ef in &extra_files {
                for cand in &[ef.as_str(), &format!("../{}", ef)] {
                    if let Ok(rtxt) = fs::read_to_string(cand) {
                        let mut pos = 0usize;
                        let mut raised = 0usize;
                        while let Some(ni) = rtxt[pos..].find("\"n\":") {
                            let chunk = &rtxt[pos + ni..];
                            let end = chunk.find('}').unwrap_or(chunk.len());
                            let obj = &chunk[..end];
                            let parse_u = |key: &str| -> Option<usize> {
                                let p = obj.find(key)? + key.len();
                                let s = obj[p..].trim_start();
                                let e = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
                                s[..e].parse().ok()
                            };
                            if let (Some(n), Some(k), Some(d)) = (parse_u("\"n\":"), parse_u("\"k\":"), parse_u("\"d\":")) {
                                if n <= max_n && k <= max_k && (d as u32) > live_lb[n][k] {
                                    live_lb[n][k] = d as u32;
                                    raised += 1;
                                }
                            }
                            pos += ni + 4;
                        }
                        if raised > 0 {
                            println!("[Tables] Raised {} {} held floor cells from {}", raised, tag, cand);
                        }
                        break;
                    }
                }
            }
        }
        Self { live_lb, live_ub, max_n, max_k }
    }

    #[inline]
    pub fn beats(&self, n: usize, k: usize, d: u32) -> bool {
        n <= self.max_n && k <= self.max_k && self.live_lb[n][k] > 0 && d > self.live_lb[n][k]
    }

    pub fn max_winning_n(&self, k: usize, d: u32) -> usize {
        let mut best = 0usize;
        for n in k..=self.max_n {
            if self.live_lb[n][k] > 0 && self.live_lb[n][k] < d {
                best = n;
            }
        }
        best
    }
}
