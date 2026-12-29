//! Small C interface over llguidance 1.7.6 for nc422 (see nc422_llg.h). The factory is set up like the Python package does it
//! (python_ext/src/py.rs LLTokenizer::py_new: default capabilities, general slices), so the masks are the official ones.
use std::{ffi::CStr, os::raw::c_char, panic::{catch_unwind, AssertUnwindSafe}, sync::Arc};

use anyhow::{bail, ensure, Result};
use llguidance::{api::TopLevelGrammar, earley::SlicedBiasComputer, toktrie::{InferenceCapabilities, TokEnv}, Matcher, ParserFactory};
use toktrie_tiktoken::TikTokenBPE;

pub struct NcTok { env: TokEnv, factory: Arc<ParserFactory>, n: usize }
pub struct NcGram { m: Matcher, n: usize }

fn u32_at(b: &[u8], p: &mut usize) -> Result<u32> {
    ensure!(b.len() >= *p + 4, "table file too short");
    let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
    *p += 4;
    Ok(v)
}

/// File: "NCTK1\n", u32 vocabulary, u32 special tokens (the first ids), u32 end token, u32 pattern length, pattern, u32 length of each token, token bytes.
fn open(path: &str) -> Result<NcTok> {
    let b = std::fs::read(path)?;
    ensure!(b.starts_with(b"NCTK1\n"), "not a table file");
    let mut p = 6;
    let (n, ns, eos, np) = (u32_at(&b, &mut p)? as usize, u32_at(&b, &mut p)? as usize, u32_at(&b, &mut p)?, u32_at(&b, &mut p)? as usize);
    ensure!(ns <= n && b.len() >= p + np + 4 * n, "table file too short");
    let pattern = std::str::from_utf8(&b[p..p + np])?.to_string();
    p += np;
    let mut lens = Vec::with_capacity(n);
    for _ in 0..n { lens.push(u32_at(&b, &mut p)? as usize); }
    ensure!(b.len() == p + lens.iter().sum::<usize>(), "table file has the wrong size");
    let (mut enc, mut special) = (Vec::with_capacity(n - ns), Vec::with_capacity(ns));
    for (i, l) in lens.iter().enumerate() {
        let t = &b[p..p + l];
        p += l;
        if i < ns { special.push((std::str::from_utf8(t)?.to_string(), i as u32)); } else { enc.push((t.to_vec(), i as u32)); }
    }
    let env = TikTokenBPE::new(enc, special, &pattern, Some(n), eos)?.to_env();
    let mut f = ParserFactory::new(&env, InferenceCapabilities::default(), &SlicedBiasComputer::general_slices())?;
    f.quiet();
    Ok(NcTok { env, factory: Arc::new(f), n })
}

fn put(msg: &str, err: *mut c_char, cap: usize) -> usize {
    if !err.is_null() && cap > 0 {
        let n = msg.len().min(cap - 1);
        unsafe { std::ptr::copy_nonoverlapping(msg.as_ptr(), err as *mut u8, n); *err.add(n) = 0; }
    }
    msg.len()
}

fn guard<T>(err: *mut c_char, cap: usize, f: impl FnOnce() -> Result<T>) -> Option<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => Some(v),
        Ok(Err(e)) => { put(&format!("{e:#}"), err, cap); None }
        Err(_) => { put("internal error in the grammar library", err, cap); None }
    }
}

#[no_mangle]
pub unsafe extern "C" fn nc_tok_open(path: *const c_char, err: *mut c_char, cap: usize) -> *mut NcTok {
    guard(err, cap, || open(CStr::from_ptr(path).to_str()?)).map_or(std::ptr::null_mut(), |t| Box::into_raw(Box::new(t)))
}
#[no_mangle]
pub unsafe extern "C" fn nc_tok_free(t: *mut NcTok) { if !t.is_null() { drop(Box::from_raw(t)); } }
#[no_mangle]
pub unsafe extern "C" fn nc_tok_size(t: *const NcTok) -> u32 { (*t).n as u32 }
#[no_mangle]
pub unsafe extern "C" fn nc_tok_encode(t: *const NcTok, s: *const u8, n: usize, out: *mut u32, cap: usize) -> usize {
    let v = guard(std::ptr::null_mut(), 0, || Ok((*t).env.tokenize_bytes(if n == 0 { &[] } else { std::slice::from_raw_parts(s, n) }))).unwrap_or_default();
    std::ptr::copy_nonoverlapping(v.as_ptr(), out, v.len().min(cap));
    v.len()
}
#[no_mangle]
pub unsafe extern "C" fn nc_gram_new(t: *const NcTok, s: *const c_char, n: usize, err: *mut c_char, cap: usize) -> *mut NcGram {
    guard(err, cap, || {
        let text = std::str::from_utf8(std::slice::from_raw_parts(s as *const u8, n))?;
        let g = if text.starts_with('{') { TopLevelGrammar::from_lark_or_grammar_list(text)? } else { TopLevelGrammar::from_lark(text.to_string()) };
        let m = Matcher::new((*t).factory.create_parser(g));
        if let Some(e) = m.get_error() { bail!("{e}"); }
        Ok(NcGram { m, n: (*t).n })
    }).map_or(std::ptr::null_mut(), |g| Box::into_raw(Box::new(g)))
}
#[no_mangle]
pub unsafe extern "C" fn nc_gram_free(g: *mut NcGram) { if !g.is_null() { drop(Box::from_raw(g)); } }
/// A second state of the same answer. Both go on independently; they share only the table of lexer states, which is a pure memory of transitions (it only grows).
/// Drafts are tried on such a copy and the copy is thrown away: the original never goes back. (rollback() of 1.7.6 - 1.9.1 leaves the last mask in a cache whose key,
/// lexer state and number of the grammar row, can be the same on another branch: llguidance issue 389.)
#[no_mangle]
pub unsafe extern "C" fn nc_gram_copy(g: *const NcGram) -> *mut NcGram {
    guard(std::ptr::null_mut(), 0, || Ok(NcGram { m: (*g).m.clone(), n: (*g).n })).map_or(std::ptr::null_mut(), |g| Box::into_raw(Box::new(g)))
}
#[no_mangle]
pub unsafe extern "C" fn nc_gram_copy_deep(g: *const NcGram) -> *mut NcGram {
    guard(std::ptr::null_mut(), 0, || Ok(NcGram { m: (*g).m.deep_clone(), n: (*g).n })).map_or(std::ptr::null_mut(), |g| Box::into_raw(Box::new(g)))
}
#[no_mangle]
pub unsafe extern "C" fn nc_gram_mask(g: *mut NcGram, w: *mut u32, nw: usize) -> i32 {
    let g = &mut *g;
    guard(std::ptr::null_mut(), 0, || {
        ensure!(nw * 32 >= g.n, "mask buffer too small");
        let v = g.m.compute_mask_or_eos()?;
        let out = std::slice::from_raw_parts_mut(w, nw);
        out.fill(0);
        let s = v.as_slice();
        let k = s.len().min(nw);
        out[..k].copy_from_slice(&s[..k]);
        if g.n % 32 != 0 { out[g.n / 32] &= (1u32 << (g.n % 32)) - 1; }
        for x in &mut out[(g.n + 31) / 32..] { *x = 0; }
        Ok(())
    }).map_or(-1, |_| 0)
}
#[no_mangle]
pub unsafe extern "C" fn nc_gram_take(g: *mut NcGram, t: u32) -> i32 { guard(std::ptr::null_mut(), 0, || (*g).m.consume_token(t)).map_or(-1, |_| 0) }
#[no_mangle]
pub unsafe extern "C" fn nc_gram_back(g: *mut NcGram, n: usize) -> i32 { guard(std::ptr::null_mut(), 0, || (*g).m.rollback(n)).map_or(-1, |_| 0) }
#[no_mangle]
pub unsafe extern "C" fn nc_gram_fits(g: *mut NcGram, t: *const u32, n: usize) -> i32 {
    guard(std::ptr::null_mut(), 0, || (*g).m.validate_tokens(if n == 0 { &[] } else { std::slice::from_raw_parts(t, n) })).map_or(-1, |k| k as i32)
}
#[no_mangle]
pub unsafe extern "C" fn nc_gram_accepting(g: *mut NcGram) -> i32 { guard(std::ptr::null_mut(), 0, || (*g).m.is_accepting()).map_or(-1, |b| b as i32) }
#[no_mangle]
pub unsafe extern "C" fn nc_gram_stopped(g: *const NcGram) -> i32 { (*g).m.is_stopped() as i32 }
#[no_mangle]
pub unsafe extern "C" fn nc_gram_error(g: *const NcGram, err: *mut c_char, cap: usize) -> usize { (*g).m.get_error().map_or(0, |e| put(&e, err, cap)) }
