// A JSON Schema "pattern" to a byte-level DFA (include/xenithium/text/json_regex.hpp): parse the ECMA-262 subset into a
// tree of code-point sets, build a Thompson NFA over UTF-8 bytes (each set split into byte-range sequences), then the
// subset construction, keeping only the states that can still reach a match.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/text/json_regex.hpp"

#include <algorithm>
#include <map>
#include <memory>

namespace xenithium::text {

namespace {

constexpr uint32_t kMaxCp = 0x10FFFF;
constexpr int kMaxRepeat = 1000;  // {n,m} bounds
constexpr size_t kMaxNfaStates = 200000;
constexpr int kMaxNest = 64;  // groups inside groups

using Ranges = std::vector<std::pair<uint32_t, uint32_t>>;  // sorted, disjoint, inclusive code-point ranges

Ranges normalise(Ranges r) {
  std::sort(r.begin(), r.end());
  Ranges out;
  for (const auto &x : r) {
    if (!out.empty() && x.first <= out.back().second + 1) out.back().second = std::max(out.back().second, x.second);
    else out.push_back(x);
  }
  return out;
}

// every scalar value (no surrogates: a JSON string's value is never one, and raw UTF-8 cannot carry it)
Ranges remove_surrogates(const Ranges &r) {
  Ranges out;
  for (auto [lo, hi] : r) {
    if (hi < 0xD800 || lo > 0xDFFF) {
      out.push_back({lo, hi});
      continue;
    }
    if (lo < 0xD800) out.push_back({lo, 0xD7FF});
    if (hi > 0xDFFF) out.push_back({0xE000, hi});
  }
  return out;
}

Ranges complement(const Ranges &r) {
  Ranges out;
  uint32_t next = 0;
  for (const auto &[lo, hi] : r) {
    if (lo > next) out.push_back({next, lo - 1});
    next = hi + 1;
  }
  if (next <= kMaxCp) out.push_back({next, kMaxCp});
  return remove_surrogates(out);
}

Ranges digit() { return {{'0', '9'}}; }
Ranges word() { return {{'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}}; }
Ranges space() {  // ECMA-262 WhiteSpace + LineTerminator
  return normalise({{0x09, 0x0D}, {0x20, 0x20}, {0xA0, 0xA0}, {0x1680, 0x1680}, {0x2000, 0x200A}, {0x2028, 0x2029}, {0x202F, 0x202F},
                    {0x205F, 0x205F}, {0x3000, 0x3000}, {0xFEFF, 0xFEFF}});
}
Ranges dot() { return complement({{0x0A, 0x0A}, {0x0D, 0x0D}, {0x2028, 0x2029}}); }  // not a line terminator
Ranges any() { return complement({}); }

// ---------------------------------------------------------------- the tree

struct Re {
  enum Kind { set, cat, alt, rep } k = cat;
  Ranges cps;  // set
  std::vector<std::unique_ptr<Re>> sub;  // cat / alt: the parts; rep: one
  int min = 0, max = -1;  // rep: max -1 = unbounded
};
using P = std::unique_ptr<Re>;

P mk_set(Ranges r) {
  P p = std::make_unique<Re>();
  p->k = Re::set;
  p->cps = std::move(r);
  return p;
}
P mk_rep(P x, int min, int max) {
  P p = std::make_unique<Re>();
  p->k = Re::rep;
  p->min = min;
  p->max = max;
  p->sub.push_back(std::move(x));
  return p;
}

// ---------------------------------------------------------------- the parser (the pattern is UTF-8)

class Parser {
 public:
  explicit Parser(const std::string &s) : s_(s) {}
  std::string err;

  P parse() {
    P root = std::make_unique<Re>();
    root->k = Re::alt;
    // top level: each branch may start with ^ and end with $; an unanchored side matches anything there
    for (;;) {
      bool head = false, tail = false;
      if (peek() == '^') {
        ++i_;
        head = true;
      }
      P b = branch(0, &tail);
      if (!err.empty()) return nullptr;
      P c = std::make_unique<Re>();
      c->k = Re::cat;
      if (!head) c->sub.push_back(mk_rep(mk_set(any()), 0, -1));
      c->sub.push_back(std::move(b));
      if (!tail) c->sub.push_back(mk_rep(mk_set(any()), 0, -1));
      root->sub.push_back(std::move(c));
      if (i_ >= s_.size()) break;
      if (s_[i_] != '|') return fail("unbalanced ')'");
      ++i_;
    }
    return root;
  }

 private:
  const std::string &s_;
  size_t i_ = 0;

  P fail(const std::string &m) {
    if (err.empty()) err = m;
    return nullptr;
  }
  bool bad(const std::string &m) {
    fail(m);
    return false;
  }
  int peek() const { return i_ < s_.size() ? static_cast<uint8_t>(s_[i_]) : -1; }

  // the next code point of the pattern (UTF-8; a bad byte stands for itself)
  uint32_t next_cp() {
    const uint8_t b = static_cast<uint8_t>(s_[i_++]);
    int n = b >= 0xF0 ? 3 : b >= 0xE0 ? 2 : b >= 0xC0 ? 1 : 0;
    uint32_t cp = n == 3 ? b & 7 : n == 2 ? b & 15 : n == 1 ? b & 31 : b;
    for (; n > 0 && i_ < s_.size() && (static_cast<uint8_t>(s_[i_]) & 0xC0) == 0x80; --n) cp = (cp << 6) | (static_cast<uint8_t>(s_[i_++]) & 63);
    return cp;
  }

  // alternatives up to ')' or the end (inside a group)
  P alternation(int depth) {
    P a = std::make_unique<Re>();
    a->k = Re::alt;
    for (;;) {
      a->sub.push_back(branch(depth, nullptr));
      if (!err.empty()) return nullptr;
      if (peek() != '|') break;
      ++i_;
    }
    return a;
  }

  // one alternative; tail (top level only): a trailing '$' is allowed there and reported
  P branch(int depth, bool *tail) {
    P c = std::make_unique<Re>();
    c->k = Re::cat;
    for (;;) {
      const int ch = peek();
      if (ch < 0 || ch == '|' || ch == ')') {
        if (ch == ')' && depth == 0) return fail("unbalanced ')'");
        return c;
      }
      if (ch == '$') {
        ++i_;
        const int after = peek();
        if (tail && (after < 0 || after == '|')) {
          *tail = true;
          return c;
        }
        return fail("'$' is supported only at the end of the pattern or of a top-level alternative");
      }
      if (ch == '^') return fail("'^' is supported only at the start of the pattern or of a top-level alternative");
      P at = atom(depth);
      if (!err.empty()) return nullptr;
      at = quantified(std::move(at));
      if (!err.empty()) return nullptr;
      c->sub.push_back(std::move(at));
    }
  }

  // {n}, {n,}, {n,m} at i_ (just after '{'): false = not a quantifier (the '{' is then a literal, as ECMA-262 Annex B)
  bool bounds(int &mn, int &mx) {
    size_t j = i_;
    auto num = [&](int &v) {
      const size_t s = j;
      long long x = 0;
      while (j < s_.size() && s_[j] >= '0' && s_[j] <= '9') x = std::min<long long>(x * 10 + (s_[j++] - '0'), 1000000);
      v = static_cast<int>(x);
      return j > s;
    };
    if (!num(mn)) return false;
    mx = mn;
    if (j < s_.size() && s_[j] == ',') {
      ++j;
      if (!num(mx)) mx = -1;
    }
    if (j >= s_.size() || s_[j] != '}') return false;
    i_ = j + 1;
    return true;
  }

  P quantified(P at) {
    {
      const int ch = peek();
      int mn = 0, mx = -1;
      if (ch == '*') {
        ++i_;
      } else if (ch == '+') {
        ++i_;
        mn = 1;
      } else if (ch == '?') {
        ++i_;
        mx = 1;
      } else if (ch == '{') {
        ++i_;
        if (!bounds(mn, mx)) {
          --i_;
          return at;
        }
        if (mn > kMaxRepeat || mx > kMaxRepeat) return fail("a repeat bound above " + std::to_string(kMaxRepeat));
        if (mx >= 0 && mx < mn) return fail("a {n,m} repeat with m < n");
      } else {
        return at;
      }
      if (peek() == '?') ++i_;  // lazy: the same set of strings
      at = mk_rep(std::move(at), mn, mx);
      // ECMA-262 refuses a quantifier on a quantifier (a{2}* is fine through a group only)
      const int n2 = peek();
      if (n2 == '*' || n2 == '+' || n2 == '?') return fail("nothing to repeat");
      return at;
    }
  }

  P atom(int depth) {
    const int ch = peek();
    if (ch == '(') {
      ++i_;
      if (depth + 1 > kMaxNest) return fail("groups nest deeper than " + std::to_string(kMaxNest));
      if (peek() == '?') {
        ++i_;
        const int k = peek();
        if (k == ':') {
          ++i_;
        } else if (k == '<' && i_ + 1 < s_.size() && s_[i_ + 1] != '=' && s_[i_ + 1] != '!') {
          const size_t close = s_.find('>', i_);
          if (close == std::string::npos) return fail("an unterminated group name");
          i_ = close + 1;
        } else {
          return fail("lookaround ((?=, (?!, (?<=, (?<!) is not supported");
        }
      }
      P a = alternation(depth + 1);
      if (!err.empty()) return nullptr;
      if (peek() != ')') return fail("a '(' without its ')'");
      ++i_;
      return a;
    }
    if (ch == '*' || ch == '+' || ch == '?') return fail("nothing to repeat");
    if (ch == '[') {
      ++i_;
      return klass();
    }
    if (ch == '.') {
      ++i_;
      return mk_set(dot());
    }
    if (ch == '\\') {
      ++i_;
      Ranges r;
      if (!escape(r, false)) return nullptr;
      return mk_set(std::move(r));
    }
    const uint32_t cp = next_cp();
    return mk_set({{cp, cp}});
  }

  int hex(size_t at) const {
    if (at >= s_.size()) return -1;
    const char c = s_[at];
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  }
  bool hexn(int n, uint32_t &v) {
    v = 0;
    for (int k = 0; k < n; ++k) {
      const int h = hex(i_ + k);
      if (h < 0) return false;
      v = v * 16 + static_cast<uint32_t>(h);
    }
    i_ += n;
    return true;
  }

  // after '\': the set it stands for (in_class: \b is a backspace there)
  bool escape(Ranges &r, bool in_class) {
    if (i_ >= s_.size()) return bad("a pattern ending in '\\'");
    const char c = s_[i_++];
    auto one = [&](uint32_t cp) {
      r = {{cp, cp}};
      return true;
    };
    switch (c) {
      case 'd': r = digit(); return true;
      case 'D': r = complement(digit()); return true;
      case 'w': r = word(); return true;
      case 'W': r = complement(word()); return true;
      case 's': r = space(); return true;
      case 'S': r = complement(space()); return true;
      case 't': return one(0x09);
      case 'n': return one(0x0A);
      case 'v': return one(0x0B);
      case 'f': return one(0x0C);
      case 'r': return one(0x0D);
      case 'b':
        if (in_class) return one(0x08);
        return bad("word boundaries (\\b, \\B) are not supported");
      case 'B': return bad("word boundaries (\\b, \\B) are not supported");
      case '0':
        if (peek() >= '0' && peek() <= '9') return bad("octal escapes are not supported");
        return one(0);
      case 'c': {
        const int l = peek();
        if (!((l >= 'a' && l <= 'z') || (l >= 'A' && l <= 'Z'))) return bad("\\c needs a letter");
        ++i_;
        return one(static_cast<uint32_t>(l) % 32);
      }
      case 'x': {
        uint32_t v;
        if (!hexn(2, v)) return bad("\\x needs two hex digits");
        return one(v);
      }
      case 'u': {
        uint32_t v;
        if (peek() == '{') {
          const size_t close = s_.find('}', i_);
          if (close == std::string::npos || close == i_ + 1 || close - i_ - 1 > 6) return bad("a bad \\u{...} escape");
          ++i_;
          if (!hexn(static_cast<int>(close - i_), v) || v > kMaxCp) return bad("a bad \\u{...} escape");
          ++i_;
        } else if (!hexn(4, v)) {
          return bad("\\u needs four hex digits");
        }
        if (v >= 0xD800 && v <= 0xDBFF && peek() == '\\' && i_ + 1 < s_.size() && s_[i_ + 1] == 'u') {  // a surrogate pair
          const size_t save = i_;
          i_ += 2;
          uint32_t lo;
          if (hexn(4, lo) && lo >= 0xDC00 && lo <= 0xDFFF) return one(0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00));
          i_ = save;
        }
        if (v >= 0xD800 && v <= 0xDFFF) return bad("a lone surrogate (\\uD800-\\uDFFF) matches no JSON string value");
        return one(v);
      }
      case 'p':
      case 'P': return bad("Unicode property escapes (\\p, \\P) are not supported");
      case 'k': return bad("backreferences are not supported");
      default:
        if (c >= '1' && c <= '9') return bad("backreferences are not supported");
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return bad(std::string("the escape \\") + c + " is not supported");
        --i_;
        return one(next_cp());  // escaped punctuation (or any other character): itself
    }
  }

  // after '[': a class up to its ']'
  P klass() {
    bool neg = false;
    if (peek() == '^') {
      ++i_;
      neg = true;
    }
    Ranges r;
    for (;;) {
      if (i_ >= s_.size()) return fail("a '[' without its ']'");
      if (s_[i_] == ']') {
        ++i_;
        break;
      }
      Ranges lo_set;
      if (s_[i_] == '\\') {
        ++i_;
        if (!escape(lo_set, true)) return nullptr;
      } else {
        const uint32_t cp = next_cp();
        lo_set = {{cp, cp}};
      }
      // a range a-b: both ends single characters; a '-' first, last or next to a class escape is a literal
      if (peek() == '-' && i_ + 1 < s_.size() && s_[i_ + 1] != ']') {
        const size_t save = i_;
        ++i_;
        Ranges hi_set;
        if (s_[i_] == '\\') {
          ++i_;
          if (!escape(hi_set, true)) return nullptr;
        } else {
          const uint32_t cp = next_cp();
          hi_set = {{cp, cp}};
        }
        const bool single = lo_set.size() == 1 && lo_set[0].first == lo_set[0].second && hi_set.size() == 1 && hi_set[0].first == hi_set[0].second;
        if (single) {
          if (hi_set[0].first < lo_set[0].first) return fail("a class range out of order");
          r.push_back({lo_set[0].first, hi_set[0].first});
          continue;
        }
        if (lo_set.size() == 1 && lo_set[0].first == lo_set[0].second) return fail("a class range with a class escape at its end");
        i_ = save;  // \d-x: the escape, then '-' and x as literals
      }
      r.insert(r.end(), lo_set.begin(), lo_set.end());
    }
    r = remove_surrogates(normalise(r));
    return mk_set(neg ? complement(r) : r);
  }
};

// ---------------------------------------------------------------- UTF-8 byte ranges of a code-point range

using ByteSeq = std::vector<std::pair<uint8_t, uint8_t>>;

int utf8_len(uint32_t cp) { return cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4; }

void utf8_encode(uint32_t cp, uint8_t *o) {
  switch (utf8_len(cp)) {
    case 1: o[0] = static_cast<uint8_t>(cp); break;
    case 2:
      o[0] = static_cast<uint8_t>(0xC0 | (cp >> 6));
      o[1] = static_cast<uint8_t>(0x80 | (cp & 63));
      break;
    case 3:
      o[0] = static_cast<uint8_t>(0xE0 | (cp >> 12));
      o[1] = static_cast<uint8_t>(0x80 | ((cp >> 6) & 63));
      o[2] = static_cast<uint8_t>(0x80 | (cp & 63));
      break;
    default:
      o[0] = static_cast<uint8_t>(0xF0 | (cp >> 18));
      o[1] = static_cast<uint8_t>(0x80 | ((cp >> 12) & 63));
      o[2] = static_cast<uint8_t>(0x80 | ((cp >> 6) & 63));
      o[3] = static_cast<uint8_t>(0x80 | (cp & 63));
  }
}

// [lo, hi] (no surrogates) as byte-range sequences: split at the encoding lengths, then until every byte position
// below the first is a full or aligned range (the split of utf8-ranges / RE2)
void utf8_seqs(uint32_t lo, uint32_t hi, std::vector<ByteSeq> &out) {
  for (uint32_t edge : {0x7Fu, 0x7FFu, 0xFFFFu})
    if (lo <= edge && hi > edge) {
      utf8_seqs(lo, edge, out);
      utf8_seqs(edge + 1, hi, out);
      return;
    }
  const int n = utf8_len(lo);
  for (int i = 1; i < n; ++i) {
    const uint32_t m = (1u << (6 * i)) - 1;
    if ((lo & ~m) != (hi & ~m)) {
      if (lo & m) {
        utf8_seqs(lo, lo | m, out);
        utf8_seqs((lo | m) + 1, hi, out);
        return;
      }
      if ((hi & m) != m) {
        utf8_seqs(lo, (hi & ~m) - 1, out);
        utf8_seqs(hi & ~m, hi, out);
        return;
      }
    }
  }
  uint8_t a[4], b[4];
  utf8_encode(lo, a);
  utf8_encode(hi, b);
  ByteSeq s;
  for (int k = 0; k < n; ++k) s.push_back({a[k], b[k]});
  out.push_back(std::move(s));
}

// ---------------------------------------------------------------- NFA

struct Nfa {
  struct Edge {
    uint8_t lo, hi;
    int to;
  };
  std::vector<std::vector<Edge>> edges;
  std::vector<std::vector<int>> eps;
  std::string err;

  int state() {
    if (edges.size() >= kMaxNfaStates) {
      if (err.empty()) err = "the pattern is too large (bounded repeats are unrolled)";
      return 0;
    }
    edges.emplace_back();
    eps.emplace_back();
    return static_cast<int>(edges.size()) - 1;
  }

  // a fragment from `in` to a new end state
  int build(const Re &r, int in) {
    if (!err.empty()) return in;
    switch (r.k) {
      case Re::set: {
        const int out = state();
        std::vector<ByteSeq> seqs;
        for (const auto &[lo, hi] : r.cps) utf8_seqs(lo, hi, seqs);
        for (const ByteSeq &s : seqs) {
          int at = in;
          for (size_t k = 0; k < s.size(); ++k) {
            const int to = k + 1 == s.size() ? out : state();
            if (!err.empty()) return out;
            edges[static_cast<size_t>(at)].push_back({s[k].first, s[k].second, to});
            at = to;
          }
        }
        return out;
      }
      case Re::cat: {
        int at = in;
        for (const auto &x : r.sub) at = build(*x, at);
        return at;
      }
      case Re::alt: {
        const int out = state();
        for (const auto &x : r.sub) {
          const int s = state();
          eps[static_cast<size_t>(in)].push_back(s);
          const int e = build(*x, s);
          eps[static_cast<size_t>(e)].push_back(out);
        }
        return out;
      }
      case Re::rep: {
        const Re &x = *r.sub[0];
        int at = in;
        for (int k = 0; k < r.min; ++k) at = build(x, at);
        if (r.max < 0) {  // x*: a loop
          const int s = state();
          eps[static_cast<size_t>(at)].push_back(s);
          const int e = build(x, s);
          eps[static_cast<size_t>(e)].push_back(s);
          const int out = state();
          eps[static_cast<size_t>(s)].push_back(out);
          return out;
        }
        const int out = state();
        for (int k = r.min; k < r.max && err.empty(); ++k) {  // optional copies, each may stop
          eps[static_cast<size_t>(at)].push_back(out);
          at = build(x, at);
        }
        eps[static_cast<size_t>(at)].push_back(out);
        return out;
      }
    }
    return in;
  }

  std::vector<uint32_t> seen;  // closure's marks: == mark = seen in this call
  uint32_t mark = 0;
  void closure(std::vector<int> &set) {
    if (seen.size() != edges.size()) seen.assign(edges.size(), 0);
    ++mark;
    std::vector<int> st = set;
    for (int s : set) seen[static_cast<size_t>(s)] = mark;
    while (!st.empty()) {
      const int s = st.back();
      st.pop_back();
      for (int t : eps[static_cast<size_t>(s)])
        if (seen[static_cast<size_t>(t)] != mark) {
          seen[static_cast<size_t>(t)] = mark;
          set.push_back(t);
          st.push_back(t);
        }
    }
    std::sort(set.begin(), set.end());
  }
};

}  // namespace

bool compile_regex(const std::string &pattern, RegexDfa &out, std::string &err) {
  Parser p(pattern);
  P root = p.parse();
  if (!root) {
    err = "pattern '" + pattern + "': " + p.err;
    return false;
  }
  Nfa nfa;
  const int start = nfa.state();
  const int end = nfa.build(*root, start);
  if (!nfa.err.empty()) {
    err = "pattern '" + pattern + "': " + nfa.err;
    return false;
  }
  // subset construction
  std::map<std::vector<int>, int32_t> ids;
  std::vector<std::vector<int>> sets;
  RegexDfa d;
  std::vector<int> s0{start};
  nfa.closure(s0);
  ids[s0] = 0;
  sets.push_back(s0);
  for (size_t at = 0; at < sets.size(); ++at) {
    if (sets.size() > static_cast<size_t>(kMaxRegexStates)) {
      err = "pattern '" + pattern + "': needs more than " + std::to_string(kMaxRegexStates) + " states";
      return false;
    }
    const std::vector<int> cur = sets[at];  // a copy: sets grows below
    d.accept.push_back(std::binary_search(cur.begin(), cur.end(), end) ? 1 : 0);
    d.next.resize(d.accept.size() * 256, -1);
    std::vector<std::vector<int>> by_byte(256);
    for (int s : cur)
      for (const auto &e : nfa.edges[static_cast<size_t>(s)])
        for (int b = e.lo; b <= e.hi; ++b) by_byte[static_cast<size_t>(b)].push_back(e.to);
    std::map<std::vector<int>, int32_t> memo;  // bytes with the same targets (most of a class) share one closure
    for (int b = 0; b < 256; ++b) {
      std::vector<int> &t = by_byte[static_cast<size_t>(b)];
      if (t.empty()) continue;
      std::sort(t.begin(), t.end());
      t.erase(std::unique(t.begin(), t.end()), t.end());
      if (const auto m = memo.find(t); m != memo.end()) {
        d.next[at * 256 + static_cast<size_t>(b)] = m->second;
        continue;
      }
      std::vector<int> c = t;
      nfa.closure(c);
      auto [it, fresh] = ids.emplace(c, static_cast<int32_t>(sets.size()));
      if (fresh) sets.push_back(std::move(c));
      memo.emplace(t, it->second);
      d.next[at * 256 + static_cast<size_t>(b)] = it->second;
    }
  }
  // keep only the states a match can still follow: a reverse walk from the accepting ones
  const size_t n = d.accept.size();
  std::vector<std::vector<int32_t>> rev(n);
  for (size_t s = 0; s < n; ++s)
    for (int b = 0; b < 256; ++b)
      if (const int32_t t = d.next[s * 256 + static_cast<size_t>(b)]; t >= 0) rev[static_cast<size_t>(t)].push_back(static_cast<int32_t>(s));
  std::vector<uint8_t> live(n, 0);
  std::vector<int32_t> st;
  for (size_t s = 0; s < n; ++s)
    if (d.accept[s]) {
      live[s] = 1;
      st.push_back(static_cast<int32_t>(s));
    }
  while (!st.empty()) {
    const int32_t s = st.back();
    st.pop_back();
    for (int32_t f : rev[static_cast<size_t>(s)])
      if (!live[static_cast<size_t>(f)]) {
        live[static_cast<size_t>(f)] = 1;
        st.push_back(f);
      }
  }
  if (!live[0]) {
    err = "pattern '" + pattern + "' matches no string";
    return false;
  }
  for (size_t i = 0; i < d.next.size(); ++i)
    if (d.next[i] >= 0 && !live[static_cast<size_t>(d.next[i])]) d.next[i] = -1;
  d.start = 0;
  out = std::move(d);
  return true;
}

bool regex_matches(const RegexDfa &d, const std::string &s) {
  int32_t at = d.start;
  for (unsigned char b : s) {
    at = d.step(at, b);
    if (at < 0) return false;
  }
  return d.accept[static_cast<size_t>(at)] != 0;
}

}  // namespace xenithium::text
