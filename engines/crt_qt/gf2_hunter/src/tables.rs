/// Loads codetables.de bounds and arXiv:2609.37056 records so every search targets
/// strictly beating BOTH live codetables.de AND the paper!

use std::fs;

pub struct CodeTables {
    /// live_lb[n][k], live_ub[n][k]
    pub live_lb: Vec<Vec<u32>>,
    pub live_ub: Vec<Vec<u32>>,
    /// post_paper_lb[n][k] = max(live_lb, paper_new_d)
    pub post_lb: Vec<Vec<u32>>,
}

impl CodeTables {
    pub fn load(path: &str) -> Self {
        let mut live_lb = vec![vec![0u32; 41]; 257];
        let mut live_ub = vec![vec![0u32; 41]; 257];

        let text = fs::read_to_string(path).expect("failed to read codetables_gf2.json");
        // Simple zero-dependency parser for {"n,k": [lo, hi], ...}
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
                // find '['
                while i < bytes.len() && bytes[i] != b'[' {
                    i += 1;
                }
                i += 1;
                let vstart = i;
                while bytes[i] != b']' {
                    i += 1;
                }
                let val = &text[vstart..i];
                let mut kparts = key.split(',');
                let n: usize = kparts.next().unwrap().trim().parse().unwrap();
                let k: usize = kparts.next().unwrap().trim().parse().unwrap();
                let mut vparts = val.split(',');
                let lo: u32 = vparts.next().unwrap().trim().parse().unwrap();
                let hi: u32 = vparts.next().unwrap().trim().parse().unwrap();
                if n <= 256 && k <= 40 {
                    live_lb[n][k] = lo;
                    live_ub[n][k] = hi;
                }
            }
            i += 1;
        }

        let mut post_lb = live_lb.clone();
        // All 22 improved entries from Table 3 of arXiv:2609.37056
        let paper: &[(usize, usize, u32)] = &[
            (172, 20, 67), (173, 20, 68),
            (171, 21, 65), (172, 21, 66), (173, 21, 66), (174, 21, 66),
            (175, 21, 67), (176, 21, 68), (177, 21, 68), (178, 21, 68),
            (180, 21, 69), (181, 21, 70), (182, 21, 70), (183, 21, 71),
            (184, 21, 72), (185, 21, 72), (186, 21, 72), (187, 21, 72),
            (200, 21, 77), (201, 21, 78),
            (188, 22, 71), (189, 22, 72),
        ];
        for &(n, k, dnew) in paper {
            if dnew > post_lb[n][k] {
                post_lb[n][k] = dnew;
            }
        }
        // Also load external_floors_2026.txt (late-2026 GitHub/Zenodo releases) if present
        for floor_path in &["external_floors_2026.txt", "../external_floors_2026.txt"] {
            if let Ok(ftxt) = fs::read_to_string(floor_path) {
                let mut raised = 0usize;
                for line in ftxt.lines() {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() == 4 && parts[0] == "GF2" {
                        if let (Ok(n), Ok(k), Ok(d)) = (
                            parts[1].parse::<usize>(),
                            parts[2].parse::<usize>(),
                            parts[3].parse::<u32>(),
                        ) {
                            if n <= 256 && k <= 40 && d > post_lb[n][k] {
                                post_lb[n][k] = d;
                                raised += 1;
                            }
                        }
                    }
                }
                if raised > 0 {
                    println!("[Tables] Raised {} GF(2) floor cells from {}", raised, floor_path);
                }
                break;
            }
        }
        // Also propagate parity extension and standard bounds just in case
        for n in 1..256 {
            for k in 1..=40 {
                if post_lb[n][k] % 2 == 1 && post_lb[n][k] + 1 > post_lb[n + 1][k] {
                    post_lb[n + 1][k] = post_lb[n][k] + 1;
                }
            }
        }

        Self { live_lb, live_ub, post_lb }
    }

    #[inline]
    pub fn beats_post(&self, n: usize, k: usize, d: u32) -> bool {
        n <= 256 && k <= 40 && d > self.post_lb[n][k]
    }

    #[inline]
    pub fn beats_live(&self, n: usize, k: usize, d: u32) -> bool {
        n <= 256 && k <= 40 && d > self.live_lb[n][k]
    }

    /// Returns the largest n <= 256 such that post_lb[n][k] < d (so any length <= max_n beats post_lb!).
    /// Returns None if no n >= min_n beats post_lb.
    pub fn max_winning_n(&self, k: usize, d: u32) -> usize {
        let mut best = 0usize;
        for n in k..=256 {
            if self.post_lb[n][k] < d {
                best = n;
            }
        }
        best
    }
}
