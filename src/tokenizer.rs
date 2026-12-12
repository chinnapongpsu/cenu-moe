use std::{collections::HashMap, ffi::c_void, fs, io, path::Path};
type P = *mut c_void;
// ICU bindings: unversioned symbols in macOS libicucore, version-suffixed
// symbols (e.g. `uregex_open_74`) in Linux libicuuc/libicui18n. build.rs
// detects the suffix and generates this block.
include!(concat!(env!("OUT_DIR"), "/icu.rs"));
struct Regex(P);
impl Drop for Regex {
    fn drop(&mut self) {
        unsafe { uregex_close(self.0) }
    }
}
pub struct Tokenizer {
    vocab: HashMap<String, usize>,
    bytes: Vec<Vec<u8>>,
    alphabet: [char; 256],
    ranks: HashMap<(usize, usize), (usize, usize)>,
    pattern: Vec<u16>,
    /// Added tokens (`<|im_start|>`, `<tool_call>`, ...) longest first. They
    /// are matched atomically in text before byte-level BPE, as in HF.
    added: Vec<(String, usize)>,
}
impl Tokenizer {
    pub fn load(dir: &Path) -> io::Result<Self> {
        let spec = json::parse(&fs::read_to_string(dir.join("tokenizer.json"))?)
            .map_err(io::Error::other)?;
        let mut alphabet = [' '; 256];
        let mut extra = 256;
        for (i, c) in alphabet.iter_mut().enumerate() {
            let code = if matches!(i,33..=126|161..=172|174..=255) {
                i
            } else {
                extra += 1;
                extra - 1
            };
            *c = char::from_u32(code as u32).unwrap();
        }
        let inverse: HashMap<_, _> = alphabet
            .iter()
            .enumerate()
            .map(|(i, c)| (*c, i as u8))
            .collect();
        let mut vocab = HashMap::new();
        let mut bytes = vec![Vec::new(); 248320];
        for (word, id) in spec["model"]["vocab"].entries() {
            let id = id
                .as_usize()
                .filter(|i| *i < bytes.len())
                .ok_or(io::Error::other("invalid vocabulary ID"))?;
            bytes[id] = word
                .chars()
                .map(|c| {
                    inverse
                        .get(&c)
                        .copied()
                        .ok_or(io::Error::other("invalid byte alphabet"))
                })
                .collect::<io::Result<_>>()?;
            vocab.insert(word.to_owned(), id);
        }
        let mut added = Vec::new();
        for token in spec["added_tokens"].members() {
            let id = token["id"]
                .as_usize()
                .filter(|i| *i < bytes.len())
                .ok_or(io::Error::other("invalid added token"))?;
            let word = token["content"]
                .as_str()
                .ok_or(io::Error::other("invalid added token"))?;
            bytes[id] = word.as_bytes().to_vec();
            vocab.insert(word.into(), id);
            added.push((word.to_owned(), id));
        }
        added.sort_by_key(|(w, _)| std::cmp::Reverse(w.len()));
        let mut ranks = HashMap::new();
        for (rank, line) in fs::read_to_string(dir.join("merges.txt"))?
            .lines()
            .enumerate()
        {
            let (a, b) = line
                .split_once(' ')
                .ok_or(io::Error::other("invalid merge"))?;
            ranks.insert((vocab[a], vocab[b]), (rank, vocab[&format!("{a}{b}")]));
        }
        let pattern = spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
            .as_str()
            .ok_or(io::Error::other("missing tokenizer regex"))?
            .encode_utf16()
            .collect();
        Ok(Self {
            vocab,
            bytes,
            alphabet,
            ranks,
            pattern,
            added,
        })
    }
    pub fn special(&self, s: &str) -> usize {
        self.vocab[s]
    }
    pub fn bytes(&self, id: usize) -> &[u8] {
        &self.bytes[id]
    }
    pub fn is_added(&self, id: usize) -> bool {
        self.added.iter().any(|(_, a)| *a == id)
    }
    /// Encodes rendered chat text: added tokens become their IDs and the
    /// text between them goes through normal BPE.
    pub fn encode_with_added(&self, text: &str, out: &mut Vec<usize>) -> io::Result<()> {
        let mut rest = text;
        while !rest.is_empty() {
            let found = rest.match_indices('<').find_map(|(i, _)| {
                self.added
                    .iter()
                    .find(|(w, _)| rest[i..].starts_with(w.as_str()))
                    .map(|(w, id)| (i, w.len(), *id))
            });
            match found {
                Some((i, len, id)) => {
                    self.encode(&rest[..i], out)?;
                    out.push(id);
                    rest = &rest[i + len..];
                }
                None => {
                    self.encode(rest, out)?;
                    break;
                }
            }
        }
        Ok(())
    }
    // Adjacent merges ordered by rank and original position. Updating just
    // the two neighboring pairs bounds work on long unbroken Thai text.
    fn merge_piece(&self, mut ids: Vec<usize>, out: &mut Vec<usize>) {
        use std::{cmp::Reverse, collections::BinaryHeap};
        if ids.is_empty() {
            return;
        }
        let n = ids.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.checked_sub(1).unwrap_or(n)).collect();
        let mut pairs = BinaryHeap::new();
        let schedule = |i: usize, j: usize, ids: &[usize], heap: &mut BinaryHeap<_>| {
            if i < n && j < n {
                if let Some(&(rank, merged)) = self.ranks.get(&(ids[i], ids[j])) {
                    heap.push(Reverse((rank, i, j, ids[i], ids[j], merged)));
                }
            }
        };
        for i in 0..n - 1 {
            schedule(i, i + 1, &ids, &mut pairs)
        }
        while let Some(Reverse((_, i, j, a, b, merged))) = pairs.pop() {
            if next[i] != j || ids[i] != a || ids[j] != b {
                continue;
            }
            ids[i] = merged;
            let following = next[j];
            next[i] = following;
            next[j] = n;
            if following < n {
                prev[following] = i
            }
            schedule(prev[i], i, &ids, &mut pairs);
            schedule(i, following, &ids, &mut pairs);
        }
        let mut i = 0;
        while i < n {
            out.push(ids[i]);
            i = next[i]
        }
    }
    pub fn encode(&self, text: &str, out: &mut Vec<usize>) -> io::Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let src: Vec<_> = text.encode_utf16().collect();
        let mut normalized = vec![0u16; src.len() * 4 + 8];
        let mut err = 0;
        unsafe {
            let n = unorm2_getNFCInstance(&mut err);
            let len = unorm2_normalize(
                n,
                src.as_ptr(),
                src.len() as i32,
                normalized.as_mut_ptr(),
                normalized.len() as i32,
                &mut err,
            );
            if err > 0 {
                return Err(io::Error::other("NFC normalization failed"));
            }
            let regex = Regex(uregex_open(
                self.pattern.as_ptr(),
                self.pattern.len() as i32,
                0,
                std::ptr::null_mut(),
                &mut err,
            ));
            if err > 0 {
                return Err(io::Error::other("unsupported tokenizer pattern"));
            }
            uregex_setText(regex.0, normalized.as_ptr(), len, &mut err);
            while uregex_findNext(regex.0, &mut err) != 0 {
                let a = uregex_start(regex.0, 0, &mut err) as usize;
                let b = uregex_end(regex.0, 0, &mut err) as usize;
                let word = String::from_utf16(&normalized[a..b]).map_err(io::Error::other)?;
                let ids: Vec<_> = word
                    .bytes()
                    .map(|b| self.vocab[&self.alphabet[b as usize].to_string()])
                    .collect();
                self.merge_piece(ids, out);
            }
            if err > 0 {
                return Err(io::Error::other("tokenization failed"));
            }
        }
        Ok(())
    }
}
