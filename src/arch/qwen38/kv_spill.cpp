// Xenithium · qwen38 Tier-2 KV spillover (model/kv_spill.hpp; the server's --kv-spill-dir / --kv-spill-gib).
//
// The prefix cache's RAM tier (prefix.cpp) holds a sequence's state outside its KV pages in pinned host memory. When
// the batch engine gives that state up - a parked sequence whose KV pages were handed to another request, a preempted
// request, an evicted cache entry - the bytes go to a directory on NVMe and the tokens behind them stay in the engine's
// Tier-2 index (core/batch_engine.cpp). The next turn whose prompt starts with those tokens reads the bytes back onto a
// slot and prefills only its new tail, instead of the whole prompt from token 0.
//
// Standard file I/O only: the store does open / write / fsync / rename, one file per record. Nothing is registered with
// the driver and nothing lives in /dev/shm (the store refuses such a directory), so the tier costs no pinned memory
// beyond the one bounce buffer here, and every file is a plain file another process can read after a restart.
//
// Two record kinds per spilled sequence:
//   kSnapshot - the snapshot's host bytes: the PLE n-gram context, then each card's snapshot pieces in snap_pieces()
//     order. pos / rope_delta / gdn_par and the card count ride in the header's own fields, so the record applies to a
//     slot exactly as snap_restore does.
//   kSlotKv   - the slot's KV page image for positions [0, tokens): for every card, every QSA layer's page buffers in
//     the fork's order (k, v, ks, vs, kc, then the drafter layer's), page by page in LOGICAL order. Physical page
//     numbers are not stored: a resume writes the bytes into whatever pages the destination slot holds, in the same
//     order, which is what makes a record portable across slots and across a pool that has moved pages around since.
//
// Device bytes move through one pinned bounce buffer, copied on that card's compute queue and waited on before the
// bytes go to the file, so what lands on disk is what the device held. A record the byte cap removed reads as a miss
// and the engine takes its cold prefill: nothing here throws, and with the store closed no part of it runs.
//
// Why batched and background (a soak test: three all-user pauses of 30-35 s while the pool shed 258K-token sessions). Every
// function here runs on the batch engine's one thread, so while a record is written no request decodes. The page-by-page path copied a
// KV image one page at a time (a ~5 KiB device copy and a queue wait per page and buffer: ~1.04 M waits for 258K tokens
// on four cards), folded its CRC a byte at a time and fsynced the 5.8 GB file before returning: 1-55.bin / 2-56.bin of
// that run took 0.47 s + 27.6 s + ~6.7 s = the 34.9 s every user waited. Now:
//   - batched copies (default; XEN_SPILL_BATCH=0 = the page-by-page path): the image's pages as runs of
//     consecutive physical pages (model::kv_spill_runs), one copy per run and buffer into a XEN_SPILL_BOUNCE_MIB (64)
//     bounce, one wait per bounce; the record's bytes are the same, in the same order. The reload is batched the same way.
//   - XEN_SPILL_ASYNC=1: the copies land in XEN_SPILL_STAGE_MIB (6144) of pinned staging chunks and a
//     model::KvSpillWriter thread writes, folds the CRC, fsyncs, renames and applies the cap; the engine thread only
//     waits when every chunk is queued. A reload or a drop of a record still being written waits for it first.
//   - a line on stderr for every save or reload that held the engine thread over 1 s (all of them with XEN_SPILL_LOG).
//
// Also:
//   - keys come from the store (KvSpill::next_key(): above every key in the directory it swept), not from a counter
//     that restarted at 1 over a directory still holding the last run's records;
//   - spill_init can run twice (writer stopped, staging and bounce released, store closed first); XEN_SPILL_BATCH=0
//     refuses XEN_SPILL_ASYNC=1 (the kill switch is the page-by-page path, writes on the engine thread); a pinned allocation
//     that fails is a smaller staging or a missed save, never an exception out of the boot or the engine loop
//     (fab_.alloc_host throws), and a short staging allocation gives a quarter back as headroom;
//   - spill_drop cancels a record still being written instead of waiting for its whole write and fsync, and unlinks a
//     committed one on the writer's commit thread (and the qwen38 adapter now forwards spill_drop at all: before, the
//     engine's drops never reached the model, so consumed records stayed on disk until the cap evicted them);
//   - a KV image carries its snapshot's key (Meta::companion): the cap keeps or evicts the two together, and a save
//     stops copying off the cards as soon as the writer failed on it (a full disk) or its snapshot record is gone;
//   - the staging chunk and the open record are released on every way out of a save (exceptions included).
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "model_internal.hpp"
#include "xenithium/model/kv_spill.hpp"
#include "xenithium/model/kv_pages.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::qwen38 {

// The record header word that holds the card count: ONE constant for every writer and reader (spill_snapshot / spill_kv write it,
// both loaders check it), so a record kind cannot be written to one word and checked at another again.
static constexpr int kAuxCards = 2;

namespace k = xenithium::kernels;
using sp = model::KvSpill;

namespace {
// The pinned bounce buffer of the page-by-page path (XEN_SPILL_BATCH=0): one page buffer's bytes at a time (a QSA
// page is tens of KiB; the largest of the shapes this arch builds stays well under it).
constexpr size_t kSpillBounce = model::kKvSpillPageBounce;

using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

bool spill_log() {
  static const bool on = util::env_flag("XEN_SPILL_LOG");
  return on;
}

// fab.alloc_host throws when the driver refuses (rt/l0.cpp); a spill buffer that cannot be pinned is a smaller
// staging or a missed save here, not an exception out of the server's boot (spill_init) or the engine's loop.
void *try_alloc_host(Fabric &fab, size_t bytes) {
  try {
    return fab.alloc_host(bytes);
  } catch (...) {
    return nullptr;
  }
}

// runs f on every way out of a scope (an exception from a device copy or a queue wait included).
template <class F>
struct ScopeExit {
  F f;
  ~ScopeExit() { f(); }
};
template <class F>
ScopeExit(F) -> ScopeExit<F>;
}  // namespace

uint64_t Model::spill_model_tag() const {
  // FNV-1a 64-bit over KvSpill::kVersion/kLayoutVersion, config.json, shard names/sizes/mtimes, architecture shape,
  // KV format, TP width, page size, and drafter settings so a layout change, different bake, KV type, or drafter never
  // loads an older index.bin.
  uint64_t h = 14695981039346656037ull;
  auto mix = [&](const void *p, size_t n) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ull;
    }
  };
  auto mix_str = [&](const std::string &s) {
    const uint64_t len = s.size();
    mix(&len, sizeof(len));
    if (!s.empty()) mix(s.data(), s.size());
  };
  const uint16_t spill_ver = model::KvSpill::kVersion;
  const uint32_t layout_ver = model::KvSpill::kLayoutVersion;
  mix(&spill_ver, sizeof(spill_ver));
  mix(&layout_ver, sizeof(layout_ver));
  mix_str(model_dir_);
  if (!model_dir_.empty()) {
    const int cfd = ::open((model_dir_ + "/config.json").c_str(), O_RDONLY);
    if (cfd >= 0) {
      uint8_t buf[8192];
      for (;;) {
        const ssize_t r = ::read(cfd, buf, sizeof(buf));
        if (r <= 0) break;
        mix(buf, static_cast<size_t>(r));
      }
      ::close(cfd);
    }
  }
  for (const auto &sh : ck_.shards()) {
    mix_str(sh.path);
    struct stat sb {};
    if (::stat(sh.path.c_str(), &sb) == 0) {
      const int64_t sz = sb.st_size;
      const int64_t mt = sb.st_mtime;
      mix(&sz, sizeof(sz));
      mix(&mt, sizeof(mt));
    }
  }
  mix(&cfg_.vocab, sizeof(cfg_.vocab));
  mix(&cfg_.layers, sizeof(cfg_.layers));
  mix(&cfg_.hidden, sizeof(cfg_.hidden));
  mix(&cfg_.experts, sizeof(cfg_.experts));
  const uint32_t kv = static_cast<uint32_t>(opt_.kv);
  const uint32_t kvs = static_cast<uint32_t>(opt_.kv_split);
  const int32_t page = kernels::kQsaPage;
  mix(&kv, sizeof(kv));
  mix(&kvs, sizeof(kvs));
  mix(&page, sizeof(page));
  mix(&nc_, sizeof(nc_));
  mix_str(opt_.mtp_dir);
  mix_str(opt_.dflash_dir);
  mix(&opt_.dflash_dense_bytes, sizeof(opt_.dflash_dense_bytes));
  return h;
}

void Model::spill_clear() {
  for (uint64_t k : spill_.keys()) spill_drop(k, 0);
}

bool Model::spill_init(const std::string &dir, uint64_t cap_bytes, std::string *err) {
  // a second call starts from nothing. An earlier version reopened the store under a running writer, released the staging
  // chunks that writer was still writing from, and kept a 4 MiB bounce that a later 64 MiB batched copy overran.
  spill_close();  // the writer drained and stopped, its staging and the bounce released
  spill_.close();
  if (dir.empty()) {
    if (err) *err = "no spill directory given";
    return false;
  }
  if (!kv_shared()) {
    if (err) *err = "kv spill requires a shared KV pool (--kv-pool-tokens > 0 or auto)";
    return false;
  }
  std::string e;
  if (!spill_.open(dir, cap_bytes, &e)) {
    if (err) *err = e;
    return false;
  }
  const model::KvSpillConfig cfg = model::kv_spill_config_from_env();
  spill_batch_ = cfg.batch;
  spill_bounce_bytes_ = cfg.bounce_bytes;
  spill_bounce_ = try_alloc_host(fab_, spill_bounce_bytes_);  // the copies' one buffer, kept for the run (none yet: the first save tries again)
  std::string note = cap_bytes > 0 ? "cap " + std::to_string(cap_bytes) + " bytes" : "uncapped";
  note += spill_batch_ ? "; batched device copies through a " + std::to_string(spill_bounce_bytes_ >> 20) + " MiB bounce"
                       : "; page-by-page device copies (XEN_SPILL_BATCH=0)";
  if (cfg.async_refused) note += "; async writer OFF: XEN_SPILL_BATCH=0 is the page-by-page path, which writes on the engine thread";
  if (cfg.async) {
    // the background writer's staging: chunks of the bounce's size (64 MiB unless XEN_SPILL_BOUNCE_MIB), pinned once
    for (size_t i = 0; i < cfg.stage_chunks; ++i) {
      void *c = try_alloc_host(fab_, cfg.chunk_bytes);
      if (!c) break;
      spill_stage_.push_back(c);
    }
    const size_t got = spill_stage_.size(), keep = model::kv_spill_stage_keep(got, cfg.stage_chunks);
    while (spill_stage_.size() > keep) {  // a short allocation: headroom back for the pinned memory the run still needs
      fab_.release(spill_stage_.back());
      spill_stage_.pop_back();
    }
    if (keep >= 2 && spill_writer_.start(spill_, spill_stage_, cfg.chunk_bytes)) {
      char buf[256];
      std::snprintf(buf, sizeof buf, "; async writer: %zu x %zu MiB pinned staging chunks (%.2f GiB)", spill_stage_.size(), cfg.chunk_bytes >> 20,
                    static_cast<double>(spill_stage_.size() * cfg.chunk_bytes) / 1073741824.0);
      note += buf;
      if (got < cfg.stage_chunks) {
        std::snprintf(buf, sizeof buf, " (%zu asked; pinning stopped at %zu, %zu given back as headroom)", cfg.stage_chunks, got, got - keep);
        note += buf;
      }
    } else {
      for (void *c : spill_stage_) fab_.release(c);
      spill_stage_.clear();
      note += "; async writer OFF (no pinned staging): records are written on the engine thread";
    }
  }
  if (err) *err = note;
  return true;
}

void Model::spill_close() {
  spill_writer_.stop();  // every queued record committed (or dropped) before its chunks go
  for (void *c : spill_stage_) fab_.release(c);
  spill_stage_.clear();
  if (spill_bounce_) {  // spill_init sizes it afresh
    fab_.release(spill_bounce_);
    spill_bounce_ = nullptr;
  }
}

void Model::spill_wait(uint64_t key) const {
  if (key == 0 || !spill_writer_.running() || !spill_writer_.pending(key)) return;
  const auto t0 = clk::now();
  spill_writer_.wait(key);
  const double ms = ms_since(t0);
  if (spill_log() || ms > 1000.0)
    std::fprintf(stderr, "qwen38 spill: waited %.0f ms for record %llu's background write before using it\n", ms,
                 static_cast<unsigned long long>(key));
}

void Model::spill_drop(uint64_t kv_key, uint64_t snap_key) {
  for (const uint64_t k : {kv_key, snap_key}) {
    if (k == 0) continue;
    // with the writer, a record still being written is cancelled (an earlier version waited here for its whole write and
    // fsync, and its commit could evict older sessions under the cap, for a record about to be deleted); a committed
    // one leaves the catalog now and its file is unlinked on the writer's commit thread, not on this one.
    if (spill_writer_.running()) spill_writer_.drop(k);
    else spill_.erase(k);
  }
}

bool Model::spill_has(uint64_t key) const {
  if (key == 0 || !spill_.is_open()) return false;
  spill_wait(key);  // a record still being written: its outcome first
  return spill_.has(key);
}

// The page buffers of one card in the fork's order (prefix.cpp's snap_fork): every QSA layer's K, V, scales and
// compressed keys, then the drafter layer's with its own KV dtype. `second` is the bytes of ONE page of that buffer.
std::vector<std::pair<void *, size_t>> Model::spill_page_bufs(int c) const {
  const Card &K = *cards_[static_cast<size_t>(c)];
  std::vector<std::pair<void *, size_t>> v;
  auto add = [&](const k::QsaCache &cc, const k::QsaShape &sh) {
    if (cc.k) v.push_back({cc.k, k::qsa_page_kv_bytes(sh)});
    if (cc.v) v.push_back({cc.v, k::qsa_page_v_bytes(sh)});
    if (cc.ks && cc.vs) {
      v.push_back({cc.ks, k::qsa_page_scale_floats(sh) * 4});
      v.push_back({cc.vs, k::qsa_page_vscale_floats(sh) * 4});
    }
    if (cc.kc) v.push_back({cc.kc, k::qsa_page_kc_elems() * 2});
  };
  for (int l : qs_.layers) add(K.qc[static_cast<size_t>(l)], qs_.shape_of(c));
  if (mtp_) {  // the drafter's layer: the target's shape with its own KV dtype (drafter.cpp)
    auto sh = qs_.shape_of(c);
    sh.kv = opt_.mtp_kv;
    add(mtp_->cards[static_cast<size_t>(c)].qc, sh);
  }
  return v;
}

// ---- the snapshot's bytes ----

uint64_t Model::spill_snapshot(int id) {
  if (!spill_.is_open() || id < 0 || id >= static_cast<int>(snaps_.size()) || !snaps_[static_cast<size_t>(id)].used) return 0;
  SnapRec &r = snaps_[static_cast<size_t>(id)];
  snap_sync();  // every queued gather of the snapshot's pieces is done before its bytes are read
  sp::Meta m;
  m.key = spill_.next_key();  // the store's (above every key on disk), not a counter that restarts at 1
  m.kind = sp::kSnapshot;
  m.slot = -1;  // the record belongs to the sequence, not to the slot: a resume lands it on any slot
  m.pos = r.pos;
  m.aux[0] = mrope_pack(r.rope_delta, r.mrope_d);  // (the tier in the low 32 bits, the M-RoPE delta above: text-only = the old word)
  m.aux[1] = r.gdn_par;
  m.aux[kAuxCards] = nc_;
  if (spill_writer_.running()) {  // XEN_SPILL_ASYNC: the bytes into staging chunks, the file in the background
    for (int c = 0; c < nc_; ++c)
      if (!r.host[c]) return 0;
    const auto t0 = clk::now();
    double back = 0;
    if (!spill_writer_.begin(m)) return 0;
    bool staged = true;
    ScopeExit unstage{[&] {
      if (staged) spill_writer_.abort();  // an exception between begin and end leaves no record open in the writer
    }};
    // put_bytes packs the pieces into one rolling chunk (an earlier version took a 64 MiB chunk per piece: five for a few KiB
    // of PLE context and four cards' tens of MiB)
    spill_writer_.put_bytes(&r.ple, sizeof r.ple, &back);
    for (int c = 0; c < nc_; ++c) spill_writer_.put_bytes(r.host[c], snap_bytes(c), &back);
    spill_writer_.end();
    staged = false;
    const double ms = ms_since(t0);
    if (spill_log() || ms > 1000.0)
      std::fprintf(stderr, "qwen38 spill: snapshot record %llu (position %lld) staged in %.0f ms (%.0f ms waiting for the writer)\n",
                   static_cast<unsigned long long>(m.key), static_cast<long long>(r.pos), ms, back);
    return m.key;
  }
  sp::Out out;
  if (!out.open(spill_, m, nullptr)) return 0;
  if (!out.write(&r.ple, sizeof r.ple)) {
    out.close();
    return 0;
  }
  for (int c = 0; c < nc_; ++c) {
    const size_t n = snap_bytes(c);
    if (!r.host[c] || !out.write(r.host[c], n)) {
      out.close();
      return 0;
    }
  }
  std::string e;
  if (!out.finish(&e)) {
    std::fprintf(stderr, "qwen38 spill: the snapshot record did not commit: %s\n", e.c_str());
    return 0;
  }
  return m.key;
}

bool Model::spill_load_snapshot(uint64_t key, int slot) {
  if (!spill_.is_open() || slot < 0 || slot >= slots()) return false;
  spill_wait(key);  // a record the background writer still holds is whole before it is read
  sp::Meta m;
  sp::In in;
  std::string e;
  if (!in.open(spill_, key, &m, &e)) return false;  // gone (the cap took it, or it was never written): the cold path
  if (m.kind != sp::kSnapshot || m.aux[kAuxCards] != nc_) {  // not a snapshot record of this card count: nothing to apply
    in.close();
    return false;
  }
  SnapRec r;  // a record of its own: the live snapshot ids are the prefix cache's, and this state comes from disk
  ScopeExit release_snap{[&] {
    snap_wait(r, false);  // every queued copy out of r.host[i] completes before unpinning/releasing, even on unwind
    for (int i = 0; i < nc_; ++i)
      if (r.host[i]) {
        fab_.release(r.host[i]);
        r.host[i] = nullptr;
      }
  }};
  r.pos = m.pos;
  r.rope_delta = mrope_unpack_tier(m.aux[0]);
  r.mrope_d = mrope_unpack_d(m.aux[0]);
  r.gdn_par = static_cast<int>(m.aux[1]);
  if (in.read(&r.ple, sizeof r.ple) != sizeof r.ple) {
    in.close();
    return false;
  }
  // Drain compute queues before transient zeMemAllocHost / VM_BIND so host pinning cannot race active GPU work.
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait_and_throw();
  for (int c = 0; c < nc_; ++c) {
    const size_t n = snap_bytes(c);
    r.host[c] = try_alloc_host(fab_, std::max<size_t>(n, 4096));
    if (!r.host[c] || in.read(r.host[c], n) != n) {
      in.close();
      return false;
    }
  }
  if (!in.finish(&e)) return false;  // a torn or rotted record: dropped, and the sequence prefills cold
  if (kv_held_tokens(slot) < r.pos) return false;  // the caller's reservation does not cover the record's positions: a miss, not a throw
  snap_apply(slot, r);  // the same application snap_restore does, from this record's buffers
  snap_wait(r);         // the copies out of the record's buffers are done before they are freed
  return true;
}

// ---- the slot's KV page image ----

uint64_t Model::spill_kv(int slot, int64_t tokens, uint64_t snap_key) {
  if (!spill_.is_open() || slot < 0 || slot >= slots() || tokens <= 0) return 0;
  const int n = std::min(model::KvPages::pages_for(tokens), kvp_.held_pages(slot));
  if (n <= 0) return 0;
  const bool async = spill_writer_.running();
  if (!spill_bounce_) {
    for (int c = 0; c < nc_; ++c) fab_.compute(c).wait_and_throw();
    if (!(spill_bounce_ = try_alloc_host(fab_, spill_bounce_bytes_ ? spill_bounce_bytes_ : kSpillBounce))) return 0;
  }
  sp::Meta m;
  m.key = spill_.next_key();  // the store's (above every key on disk)
  m.kind = sp::kSlotKv;
  m.slot = slot;
  m.pos = tokens;  // the positions the image covers (its logical page count follows it)
  m.aux[0] = nc_;  // kept for old readers
  m.aux[kAuxCards] = nc_;  // the card count spill_load_kv checks (it once checked aux[2], which spill_kv never wrote: every KV load was rejected)
  m.companion = snap_key;  // the cap keeps or evicts the image with its snapshot record; without it the image is not committed
  const auto t0 = clk::now();
  double dev_ms = 0, file_ms = 0, back_ms = 0, commit_ms = 0;
  uint64_t bytes = 0;
  size_t nruns = 0;
  sp::Out out;  // (its destructor removes the .tmp on any way out before finish())
  bool staged = false;  // a record open in the background writer
  ScopeExit unstage{[&] {
    if (staged) spill_writer_.abort();  // every way out before end(): the open record goes (its .tmp too)
  }};
  if (!async && !out.open(spill_, m, nullptr)) return 0;
  if (!spill_batch_ && !async) {  // one page at a time (XEN_SPILL_BATCH=0)
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      q.wait();  // what the slot held is settled before its pages are read
      for (const auto &[base, per] : spill_page_bufs(c)) {
        if (!base || per == 0) continue;
        unsigned char *buf = static_cast<unsigned char *>(spill_bounce_);
        void *big = nullptr;
        if (per > kSpillBounce) {  // a shape larger than the bounce (none of this arch's are): an exact allocation
          big = try_alloc_host(fab_, per);
          if (!big) {
            out.close();
            return 0;
          }
          buf = static_cast<unsigned char *>(big);
        }
        for (int i = 0; i < n; ++i) {
          const int phys = kvp_.page(slot, i);
          q.memcpy(buf, static_cast<unsigned char *>(base) + static_cast<size_t>(phys) * per, per);
          q.wait();
          if (!out.write(buf, per)) {
            if (big) fab_.release(big);
            out.close();
            return 0;
          }
          bytes += per;
        }
        if (big) fab_.release(big);
      }
    }
    nruns = static_cast<size_t>(n);
  } else {
    // runs of consecutive physical pages, one copy per run and buffer into a bounce (or a staging chunk), one
    // queue wait per bounce. The walk's order is the page-by-page order above, so the record's bytes are the same.
    const auto runs = model::kv_spill_runs(n, [&](int i) { return kvp_.page(slot, i); });
    nruns = runs.size();
    const size_t cap = async ? spill_writer_.chunk_bytes() : spill_bounce_bytes_;
    bool ok = true;
    // the save stops at the next chunk once it can no longer commit: the writer failed on it (a full disk, an
    // I/O error) or its snapshot record is gone (failed, or the cap took it). An earlier version copied the rest of a 5.8 GB image off
    // the cards into chunks the writer then threw away.
    const auto doomed = [&] {
      if (spill_writer_.failed(m.key)) return true;
      return snap_key != 0 && !spill_writer_.pending(snap_key) && !spill_.has(snap_key);
    };
    if (async) {
      if (!spill_writer_.begin(m)) return 0;
      staged = true;
    }
    for (int c = 0; c < nc_ && ok; ++c) {
      auto &q = fab_.compute(c);
      q.wait();  // what the slot held is settled before its pages are read
      const auto bufs = spill_page_bufs(c);
      std::vector<size_t> per(bufs.size());
      for (size_t b = 0; b < bufs.size(); ++b) per[b] = bufs[b].first ? bufs[b].second : 0;
      unsigned char *chunk = nullptr;  // taken when the first piece needs it, so the last flush takes none it would not use
      // a chunk still held on the way out of this card (a stop, an exception from a copy or a wait): the copies
      // into it are waited for first (the bounce too: a later spill_close frees it), then a staging chunk goes back to
      // the writer; an earlier version lost it, and take() then waited for ever.
      ScopeExit return_chunk{[&] {
        if (!chunk) return;
        try {
          q.wait();
        } catch (...) {
        }
        if (async) spill_writer_.give_back(chunk);
        chunk = nullptr;
      }};
      model::kv_spill_walk(
          per, runs, cap,
          [&](size_t b, size_t src, size_t dst, size_t len) {
            if (!ok) return;
            if (!chunk) chunk = async ? spill_writer_.take(&back_ms) : static_cast<unsigned char *>(spill_bounce_);
            q.memcpy(chunk + dst, static_cast<unsigned char *>(bufs[b].first) + src, len);
          },
          [&](size_t fill) {
            if (!ok || !chunk) return;
            const auto tw = clk::now();
            q.wait();
            dev_ms += ms_since(tw);
            bytes += fill;
            if (async) {
              spill_writer_.put(chunk, fill);
              chunk = nullptr;
              if (doomed()) ok = false;
            } else {
              const auto tf = clk::now();
              ok = out.write(chunk, fill);
              file_ms += ms_since(tf);
              chunk = nullptr;
            }
          });
    }
    if (!ok) {  // a write failed (synchronous), or the writer can no longer commit the record (async)
      if (async) {
        std::fprintf(stderr, "qwen38 spill: KV image of slot %d (record %llu) stopped after %.2f GiB: %s\n", slot,
                     static_cast<unsigned long long>(m.key), static_cast<double>(bytes) / 1073741824.0,
                     spill_writer_.failed(m.key) ? "the writer could not write it" : "its snapshot record is gone");
      }
      out.close();
      return 0;  // (unstage aborts the writer's record)
    }
  }
  if (async) {
    spill_writer_.end();
    staged = false;
  } else {
    const auto tc = clk::now();
    std::string e;
    if (!out.finish(&e)) {
      std::fprintf(stderr, "qwen38 spill: the KV page record did not commit: %s\n", e.c_str());
      return 0;
    }
    commit_ms = ms_since(tc);
  }
  const double ms = ms_since(t0);
  if (spill_log() || ms > 1000.0)
    std::fprintf(stderr,
                 "qwen38 spill: KV image of slot %d, %lld tokens (%.2f GiB, %zu runs of pages): %.0f ms on the engine thread "
                 "(device copies %.0f ms, file writes %.0f ms, fsync + commit %.0f ms, waiting for the writer %.0f ms)%s\n",
                 slot, static_cast<long long>(tokens), static_cast<double>(bytes) / 1073741824.0, nruns, ms, dev_ms, file_ms, commit_ms,
                 back_ms, async ? "; the writer commits it in the background" : (spill_batch_ ? "" : "; page by page (XEN_SPILL_BATCH=0)"));
  return m.key;
}

bool Model::spill_load_kv(uint64_t key, int slot, int64_t tokens) {
  if (!spill_.is_open() || slot < 0 || slot >= slots() || tokens <= 0) return false;
  spill_wait(key);  // a record the background writer still holds is whole before it is read
  const int n = model::KvPages::pages_for(tokens);
  if (kvp_.held_pages(slot) < n) return false;  // the caller must reserve the positions the record covers
  sp::Meta m;
  sp::In in;
  std::string e;
  if (!in.open(spill_, key, &m, &e)) return false;
  if (m.kind != sp::kSlotKv || m.aux[kAuxCards] != nc_) {
    in.close();
    return false;
  }
  if (!spill_bounce_ && !(spill_bounce_ = try_alloc_host(fab_, spill_bounce_bytes_ ? spill_bounce_bytes_ : kSpillBounce))) return false;
  const auto t0 = clk::now();
  if (!spill_batch_) {  // one page at a time (XEN_SPILL_BATCH=0)
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(c);
      for (const auto &[base, per] : spill_page_bufs(c)) {
        if (!base || per == 0) continue;
        unsigned char *buf = static_cast<unsigned char *>(spill_bounce_);
        void *big = nullptr;
        if (per > kSpillBounce) {
          big = try_alloc_host(fab_, per);
          if (!big) {
            in.close();
            return false;
          }
          buf = static_cast<unsigned char *>(big);
        }
        for (int i = 0; i < n; ++i) {
          if (in.read(buf, per) != per) {
            if (big) fab_.release(big);
            in.close();
            return false;
          }
          const int phys = kvp_.page(slot, i);
          q.memcpy(static_cast<unsigned char *>(base) + static_cast<size_t>(phys) * per, buf, per);
          q.wait();
        }
        if (big) fab_.release(big);
      }
    }
  } else {
    // the same walk as the save: a bounce's bytes read from the file, then one copy per run piece, one wait
    const auto runs = model::kv_spill_runs(n, [&](int i) { return kvp_.page(slot, i); });
    struct Piece {
      size_t b, src, dst, len;
    };
    std::vector<Piece> pend;
    unsigned char *buf = static_cast<unsigned char *>(spill_bounce_);
    bool ok = true;
    for (int c = 0; c < nc_ && ok; ++c) {
      auto &q = fab_.compute(c);
      // an exception between a flush's copies and its wait leaves copies out of the bounce in flight;
      // they are waited for on the way out (a later spill_close frees the bounce). An idle queue's wait otherwise.
      ScopeExit settle_copies{[&] {
        try {
          q.wait();
        } catch (...) {
        }
      }};
      const auto bufs = spill_page_bufs(c);
      std::vector<size_t> per(bufs.size());
      for (size_t b = 0; b < bufs.size(); ++b) per[b] = bufs[b].first ? bufs[b].second : 0;
      model::kv_spill_walk(
          per, runs, spill_bounce_bytes_, [&](size_t b, size_t src, size_t dst, size_t len) { pend.push_back({b, src, dst, len}); },
          [&](size_t fill) {
            if (ok && in.read(buf, fill) != fill) ok = false;
            if (ok) {
              for (const Piece &p : pend) q.memcpy(static_cast<unsigned char *>(bufs[p.b].first) + p.src, buf + p.dst, p.len);
              q.wait();  // the bounce is read again by the next flush
            }
            pend.clear();
          });
    }
    if (!ok) {
      in.close();
      return false;
    }
  }
  if (!in.finish(&e)) return false;  // the bytes are not the ones that were written: the cold prefill runs instead
  const double ms = ms_since(t0);
  if (spill_log() || ms > 1000.0)
    std::fprintf(stderr, "qwen38 spill: KV image of %lld tokens back onto slot %d in %.0f ms on the engine thread%s\n",
                 static_cast<long long>(tokens), slot, ms, spill_batch_ ? "" : " (page by page, XEN_SPILL_BATCH=0)");
  return true;
}

}  // namespace xenithium::arch::qwen38
