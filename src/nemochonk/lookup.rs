//! Prompt lookup index and calibrated acceptance model ported from Splash (`LookupProposals.hpp`/`.cpp`).
//!
//! Tracks the latest earlier occurrence of the longest reversed-token suffix (lengths 3..=64) in a
//! compressed trie with open-addressing overflow, and predicts per-depth continuation acceptance
//! probabilities from a fitted `[length][depth][agreement]` prior table updated with exponentially
//! decayed online counts (separate tables for greedy and sampled requests).

/// How a lookup-proposed token compares against the draft model's candidate set at the same depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum LookupAgreement {
    Top = 0,
    Candidate = 1,
    Absent = 2,
    Unknown = 3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LookupMatch {
    /// Matched suffix length (`0` when no match exists).
    pub length: usize,
    /// Token index of the earlier occurrence's final token.
    pub end: usize,
}

const K_LEAF: u32 = 1 << 31;
const K_INITIAL_SLOTS: usize = 256;

#[derive(Clone, Copy, Default)]
struct Branch {
    token: u32,
    child: u32,
}

#[derive(Clone, Copy, Default)]
struct Node {
    depth: u32,
    end: u32,
    first: Branch,
    second: Branch,
}

#[derive(Clone, Copy, Default)]
struct Edge {
    parent: u32,
    child: u32,
}

/// Compressed suffix trie matching the latest earlier occurrence of the newest tokens (reversed).
#[derive(Clone)]
pub struct LookupIndex {
    tokens: Vec<u32>,
    nodes: Vec<Node>,
    table: Vec<Edge>,
    occupied: usize,
    last_match: LookupMatch,
}

impl Default for LookupIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl LookupIndex {
    pub const MIN_MATCH: usize = 3;
    pub const MAX_MATCH: usize = 64;

    pub fn new() -> Self {
        Self {
            tokens: Vec::new(),
            nodes: vec![Node::default()],
            table: vec![Edge::default(); K_INITIAL_SLOTS],
            occupied: 0,
            last_match: LookupMatch::default(),
        }
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn last_match(&self) -> LookupMatch {
        self.last_match
    }

    /// Up to `count` tokens immediately following the matched occurrence.
    pub fn proposals(&self, count: usize) -> &[u32] {
        if self.last_match.length == 0 || count == 0 {
            return &[];
        }
        let begin = self.last_match.end + 1;
        if begin >= self.tokens.len() {
            return &[];
        }
        let end = (begin + count).min(self.tokens.len());
        &self.tokens[begin..end]
    }

    #[inline]
    fn latest(&self, child: u32) -> u32 {
        if (child & K_LEAF) != 0 {
            child ^ K_LEAF
        } else {
            self.nodes[child as usize].end
        }
    }

    fn locate(&self, parent: u32, pos: u32) -> usize {
        let depth = self.nodes[parent as usize].depth;
        let token = self.tokens[(pos - depth) as usize];
        let mut key = ((parent as u64) << 32) | (token as u64);
        if parent == 0 {
            key ^= (self.tokens[(pos - 1) as usize] as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            key ^= (self.tokens[(pos - 2) as usize] as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
        }
        key = (key ^ (key >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        key = (key ^ (key >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let mask = self.table.len() - 1;
        let mut at = ((key ^ (key >> 31)) as usize) & mask;
        loop {
            let e = self.table[at];
            if e.child == 0 {
                return at;
            }
            if e.parent == parent {
                let prev = self.latest(e.child);
                if self.tokens[(prev - depth) as usize] == token
                    && (parent != 0
                        || (self.tokens[(prev - 1) as usize] == self.tokens[(pos - 1) as usize]
                            && self.tokens[(prev - 2) as usize] == self.tokens[(pos - 2) as usize]))
                {
                    return at;
                }
            }
            at = (at + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let new_len = self.table.len() * 2;
        let old = std::mem::replace(&mut self.table, vec![Edge::default(); new_len]);
        for e in old {
            if e.child != 0 {
                let pos = self.latest(e.child);
                let at = self.locate(e.parent, pos);
                self.table[at] = e;
            }
        }
    }

    fn extend(&mut self, pos: u32) {
        if (self.occupied + 1) * 4 > self.table.len() * 3 {
            self.grow();
        }
        self.last_match = LookupMatch::default();
        let mut parent = 0u32;
        loop {
            let node_depth = self.nodes[parent as usize].depth;
            let token = self.tokens[(pos - node_depth) as usize];
            enum Link {
                First(usize),
                Second(usize),
                Table(usize),
            }
            let link = if parent != 0 && self.nodes[parent as usize].first.token == token {
                Link::First(parent as usize)
            } else if parent != 0 && self.nodes[parent as usize].second.token == token {
                Link::Second(parent as usize)
            } else {
                let at = self.locate(parent, pos);
                if self.table[at].child == 0 {
                    self.table[at] = Edge { parent, child: K_LEAF | pos };
                    self.occupied += 1;
                    return;
                }
                Link::Table(at)
            };
            let child = match link {
                Link::First(i) => self.nodes[i].first.child,
                Link::Second(i) => self.nodes[i].second.child,
                Link::Table(i) => self.table[i].child,
            };
            let old = self.latest(child);
            let depth = if (child & K_LEAF) != 0 {
                (Self::MAX_MATCH as u32).min(old + 1)
            } else {
                self.nodes[child as usize].depth
            };
            let mut common = if parent != 0 { node_depth + 1 } else { Self::MIN_MATCH as u32 };
            while common < depth && self.tokens[(pos - common) as usize] == self.tokens[(old - common) as usize] {
                common += 1;
            }
            self.last_match = LookupMatch {
                length: common as usize,
                end: old as usize,
            };
            let set_link = |this: &mut Self, val: u32| match link {
                Link::First(i) => this.nodes[i].first.child = val,
                Link::Second(i) => this.nodes[i].second.child = val,
                Link::Table(i) => this.table[i].child = val,
            };
            if (child & K_LEAF) != 0 && common == depth {
                set_link(self, K_LEAF | pos);
                return;
            }
            if common < depth {
                let new_id = self.nodes.len() as u32;
                let old_tok = self.tokens[(old - common) as usize];
                let new_tok = self.tokens[(pos - common) as usize];
                set_link(self, new_id);
                self.nodes.push(Node {
                    depth: common,
                    end: pos,
                    first: Branch { token: old_tok, child },
                    second: Branch { token: new_tok, child: K_LEAF | pos },
                });
                return;
            }
            self.nodes[child as usize].end = pos;
            parent = child;
        }
    }

    pub fn append(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        assert!(self.tokens.len() + tokens.len() < (K_LEAF as usize), "lookup index overflow");
        let begin = self.tokens.len();
        self.tokens.extend_from_slice(tokens);
        let start = begin.max(Self::MIN_MATCH - 1);
        for pos in start..self.tokens.len() {
            self.extend(pos as u32);
        }
    }

    /// Ensure the index contains exactly `tokens` (appending any uncommitted suffix).
    pub fn sync_to(&mut self, tokens: &[u32]) {
        if tokens.len() > self.tokens.len() {
            self.append(&tokens[self.tokens.len()..]);
        }
    }

    /// Append `anchor` and return up to `count` follow-up tokens plus the match metadata.
    pub fn draft_after(&mut self, anchor: u32, count: usize) -> (Vec<u32>, LookupMatch) {
        self.append(&[anchor]);
        let m = self.last_match;
        let out = self.proposals(count).to_vec();
        (out, m)
    }
}

#[derive(Clone, Copy, Default)]
struct Count {
    accepted: f64,
    labels: f64,
}

/// Fitted acceptance probability model `[length_bucket][depth_bucket][agreement]`, with separate
/// decayed online count tables for greedy (`samples = false`) and sampled (`samples = true`).
#[derive(Clone)]
pub struct LookupAcceptance {
    counts: [[[[Count; Self::AGREEMENTS]; Self::DEPTH_BUCKETS]; Self::LENGTH_BUCKETS]; 2],
}

impl Default for LookupAcceptance {
    fn default() -> Self {
        Self::new()
    }
}

impl LookupAcceptance {
    pub const LENGTH_BUCKETS: usize = 6;
    pub const DEPTH_BUCKETS: usize = 6;
    pub const AGREEMENTS: usize = 4;
    pub const PRIOR_LABELS: f64 = 4.0;
    pub const HALF_LIFE: f64 = 4096.0;
    /// A lookup copy whose cumulative probability fills the verify block at or above `K_SURE`
    /// runs without invoking the draft model.
    pub const K_SURE: f32 = 0.9;

    // Fitted priors from Splash `LookupProposals.hpp` (greedy decode traces).
    const PRIOR: [[[f32; Self::AGREEMENTS]; Self::DEPTH_BUCKETS]; Self::LENGTH_BUCKETS] = [
        [
            [0.966, 0.214, 0.125, 0.648],
            [0.973, 0.307, 0.232, 0.709],
            [0.980, 0.516, 0.559, 0.787],
            [0.979, 0.652, 0.732, 0.830],
            [0.973, 0.569, 0.551, 0.856],
            [0.979, 0.634, 0.617, 0.911],
        ],
        [
            [0.975, 0.249, 0.153, 0.749],
            [0.980, 0.349, 0.276, 0.798],
            [0.985, 0.564, 0.614, 0.857],
            [0.984, 0.694, 0.775, 0.888],
            [0.980, 0.616, 0.607, 0.906],
            [0.984, 0.678, 0.670, 0.943],
        ],
        [
            [0.981, 0.307, 0.163, 0.812],
            [0.985, 0.419, 0.292, 0.851],
            [0.989, 0.634, 0.633, 0.897],
            [0.988, 0.753, 0.789, 0.920],
            [0.985, 0.682, 0.626, 0.933],
            [0.989, 0.738, 0.688, 0.960],
        ],
        [
            [0.987, 0.327, 0.220, 0.867],
            [0.990, 0.441, 0.374, 0.896],
            [0.992, 0.655, 0.714, 0.929],
            [0.992, 0.770, 0.844, 0.946],
            [0.990, 0.702, 0.708, 0.955],
            [0.992, 0.756, 0.761, 0.973],
        ],
        [
            [0.995, 0.648, 0.439, 0.935],
            [0.996, 0.750, 0.624, 0.950],
            [0.997, 0.878, 0.874, 0.967],
            [0.997, 0.927, 0.937, 0.975],
            [0.996, 0.899, 0.871, 0.979],
            [0.997, 0.921, 0.898, 0.988],
        ],
        [
            [0.999, 0.955, 0.859, 0.993],
            [1.000, 0.972, 0.928, 0.995],
            [1.000, 0.988, 0.982, 0.997],
            [1.000, 0.993, 0.992, 0.997],
            [1.000, 0.990, 0.981, 0.998],
            [1.000, 0.993, 0.986, 0.999],
        ],
    ];

    pub fn new() -> Self {
        Self {
            counts: [[[[Count::default(); Self::AGREEMENTS]; Self::DEPTH_BUCKETS]; Self::LENGTH_BUCKETS]; 2],
        }
    }

    #[inline]
    pub fn length_bucket(length: usize) -> usize {
        debug_assert!(length >= LookupIndex::MIN_MATCH);
        let bit_width = (usize::BITS - length.leading_zeros()) as usize;
        bit_width.saturating_sub(2).min(Self::LENGTH_BUCKETS - 1)
    }

    #[inline]
    pub fn depth_bucket(depth: usize) -> usize {
        let bit_width = (usize::BITS - depth.leading_zeros()) as usize;
        bit_width.min(Self::DEPTH_BUCKETS - 1)
    }

    pub fn rate(&self, samples: bool, length: usize, depth: usize, agreement: LookupAgreement) -> f32 {
        let l = Self::length_bucket(length);
        let d = Self::depth_bucket(depth);
        let a = agreement as usize;
        let c = self.counts[usize::from(samples)][l][d][a];
        let prior = Self::PRIOR[l][d][a] as f64;
        ((c.accepted + Self::PRIOR_LABELS * prior) / (c.labels + Self::PRIOR_LABELS)) as f32
    }

    /// Cumulative acceptance probability for each of the first `tokens` tokens before the draft runs.
    pub fn chances(&self, samples: bool, length: usize, tokens: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(tokens);
        let mut chance = 1.0f32;
        for depth in 0..tokens {
            chance *= self.rate(samples, length, depth, LookupAgreement::Unknown);
            out.push(chance);
        }
        out
    }

    /// Whether a lane verifying `rows` total rows (including the anchor) should still run DFlash2.
    pub fn needs_draft(chances: &[f32], rows: usize) -> bool {
        let tokens = rows.max(2) - 1;
        chances.len() < tokens || chances[tokens - 1] < Self::K_SURE
    }

    /// Update decayed counts with the observed outcome along a lookup chain (`accepted` <= `verified.len()`).
    pub fn observe(&mut self, samples: bool, length: usize, verified: &[LookupAgreement], accepted: usize) {
        if length < LookupIndex::MIN_MATCH || verified.is_empty() {
            return;
        }
        let accepted = accepted.min(verified.len());
        let l = Self::length_bucket(length);
        let labels = (accepted + 1).min(verified.len());
        let decay = (-((labels as f64) / Self::HALF_LIFE)).exp2();
        let table = &mut self.counts[usize::from(samples)];
        for depths in table.iter_mut() {
            for agreements in depths.iter_mut() {
                for c in agreements.iter_mut() {
                    c.accepted *= decay;
                    c.labels *= decay;
                }
            }
        }
        for (depth, &agr) in verified.iter().take(labels).enumerate() {
            let cells = &mut table[l][Self::depth_bucket(depth)];
            let label = if depth < accepted { 1.0 } else { 0.0 };
            cells[agr as usize].accepted += label;
            cells[agr as usize].labels += 1.0;
            if agr != LookupAgreement::Unknown {
                cells[LookupAgreement::Unknown as usize].accepted += label;
                cells[LookupAgreement::Unknown as usize].labels += 1.0;
            }
        }
    }
}

/// Classify a lookup token against the draft slot's candidate list (highest-scored first).
pub fn agreement_for_slot(token: u32, chosen: u32, cands: &[(u32, f32, f32)]) -> LookupAgreement {
    if cands.is_empty() {
        return LookupAgreement::Unknown;
    }
    if token == chosen {
        LookupAgreement::Top
    } else if cands.iter().any(|&(id, _, _)| id == token) {
        LookupAgreement::Candidate
    } else {
        LookupAgreement::Absent
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trie_finds_longest_and_latest_match() {
        let mut idx = LookupIndex::new();
        idx.append(&[10, 20, 30, 40, 50, 60, 10, 20, 30, 70, 80, 10, 20, 30, 40]);
        assert_eq!(idx.last_match().length, 4);
        assert_eq!(idx.proposals(3), &[50, 60, 10]);

        idx.append(&[99, 10, 20, 30]);
        assert_eq!(idx.last_match().length, 3);
        assert_eq!(idx.proposals(2), &[40, 99]);
    }

    #[test]
    fn trie_handles_repeated_runs_and_grows_table() {
        let mut idx = LookupIndex::new();
        let mut seq = Vec::new();
        for i in 0..400u32 {
            seq.push(i % 7);
        }
        idx.append(&seq);
        assert!(idx.last_match().length >= 3);
        assert_eq!(idx.last_match().length, LookupIndex::MAX_MATCH);
        assert!(!idx.proposals(4).is_empty());
    }

    #[test]
    fn acceptance_prior_and_draft_skip() {
        let mut acc = LookupAcceptance::new();
        let short = acc.chances(false, 3, 4);
        assert!(LookupAcceptance::needs_draft(&short, 5));
        let long = acc.chances(false, 64, 8);
        assert!(!LookupAcceptance::needs_draft(&long, 9));
        let r0 = acc.rate(false, 4, 0, LookupAgreement::Top);
        let r1 = acc.rate(false, 4, 0, LookupAgreement::Absent);
        assert!(r0 > r1);
        let before = acc.rate(false, 4, 0, LookupAgreement::Unknown);
        for _ in 0..8 {
            acc.observe(false, 4, &[LookupAgreement::Absent], 0);
        }
        let after = acc.rate(false, 4, 0, LookupAgreement::Unknown);
        assert!(after < before);
        // Sampled table stays independent from greedy observations.
        assert!((acc.rate(true, 4, 0, LookupAgreement::Unknown) - before).abs() < 1e-6);
    }

    #[test]
    fn buckets_match_splash() {
        assert_eq!(LookupAcceptance::length_bucket(3), 0);
        assert_eq!(LookupAcceptance::length_bucket(4), 1);
        assert_eq!(LookupAcceptance::length_bucket(7), 1);
        assert_eq!(LookupAcceptance::length_bucket(8), 2);
        assert_eq!(LookupAcceptance::length_bucket(16), 3);
        assert_eq!(LookupAcceptance::length_bucket(32), 4);
        assert_eq!(LookupAcceptance::length_bucket(64), 5);
        assert_eq!(LookupAcceptance::depth_bucket(0), 0);
        assert_eq!(LookupAcceptance::depth_bucket(1), 1);
        assert_eq!(LookupAcceptance::depth_bucket(2), 2);
        assert_eq!(LookupAcceptance::depth_bucket(3), 2);
        assert_eq!(LookupAcceptance::depth_bucket(4), 3);
        assert_eq!(LookupAcceptance::depth_bucket(8), 4);
        assert_eq!(LookupAcceptance::depth_bucket(16), 5);
    }
}
