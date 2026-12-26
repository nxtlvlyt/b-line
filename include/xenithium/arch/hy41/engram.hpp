// B-Line · Hy4.1-flash zero-VRAM HY41ENG1 Engram store (bit-exact FP8-E4M3 & INT8, RAM mmap + async NVMe pread).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::arch::hy41 {

enum class EngramBackend { mmap, pread };

enum class EngramPrefaultMode { off, on, auto_mode };

// Minimum host MemAvailable headroom ABOVE total_bytes() required for XEN_HY41_ENGRAM_PREFAULT=auto
// (32 GiB -> enables automatically on 128 GB+ hosts for 61.5 GiB Engram-FP8; strictly OFF on <= 64 GB hosts).
inline constexpr uint64_t kEngramPrefaultAutoHeadroomBytes = uint64_t{32} << 30;

// Parse XEN_HY41_ENGRAM_PREFAULT ("auto" / "1" / "on" / "true" / "0" / "off" / "false"; unset/unknown -> auto_mode).
EngramPrefaultMode parse_engram_prefault_env(const char *env);

// Pure policy helper (shared by EngramStore and unit tests):
// - Strictly OFF when backend != EngramBackend::mmap or total_bytes == 0.
// - mode == off -> false; mode == on -> true.
// - mode == auto_mode -> true iff mem_avail_bytes >= total_bytes + headroom_bytes (overflow-safe).
bool should_prefault_engram(EngramBackend backend, EngramPrefaultMode mode,
                            uint64_t total_bytes, uint64_t mem_avail_bytes,
                            uint64_t headroom_bytes = kEngramPrefaultAutoHeadroomBytes);

// Runtime telemetry for the pread 2-way set-associative decoded BF16 row cache
// (allocated ONLY in EngramBackend::pread mode; 0 bytes / 0 overhead in mmap/mlock mode).
struct EngramCacheStats {
  uint64_t hits = 0;         // 2-way cache hits (avoided ::pread)
  uint64_t misses = 0;       // 2-way cache misses (issued ::pread + populated cache)
  uint64_t dedup_hits = 0;   // intra-batch duplicate hits (zero cache lock, zero ::pread)
  uint64_t pread_calls = 0;  // actual ::pread syscalls issued via the cached path
  size_t capacity_rows = 0;  // total cached BF16 row slots (2 * n_sets)
  size_t bytes = 0;          // host RAM bytes allocated by the cache (0 in mmap or disabled)
};

// Parse XEN_HY41_ENGRAM_CACHE_MB (default 256 MiB across 4 layers; 0/off/false disables; clamped to [0, 65536]).
size_t parse_engram_cache_mb_env(const char *env);

// Parse XEN_HY41_ENGRAM_BACKEND ("mmap" or "pread"). Sets `*is_explicit = true` ONLY when `env` parses to a valid
// backend name; unrecognized/empty strings default to EngramBackend::mmap with `*is_explicit = false`.
inline EngramBackend parse_engram_backend_env(const char *env, bool *is_explicit = nullptr) {
  if (is_explicit) *is_explicit = false;
  if (!env || !env[0]) return EngramBackend::mmap;
  if (std::string_view(env) == "pread") {
    if (is_explicit) *is_explicit = true;
    return EngramBackend::pread;
  }
  if (std::string_view(env) == "mmap") {
    if (is_explicit) *is_explicit = true;
    return EngramBackend::mmap;
  }
  return EngramBackend::mmap;
}

// Bit-exact IEEE-like FP8 E4M3FN (PyTorch torch.float8_e4m3fn) byte -> float32 LUT (0.000000 max error).
float fp8_e4m3fn_to_f32(uint8_t b);
uint16_t f32_to_bf16_rne(float f);
float bf16_to_f32(uint16_t h);

// Decode a single HY41ENG1 row into 96 bf16 values:
//   mode == 1 (100 B): 96 B fp8_e4m3fn + 4 B LE f32 scale (bit-exact match to upstream `_fp8_round_trip`)
//   mode == 2 (100 B): 96 B int8 + 4 B LE f32 scale
//   mode == 3 ( 54 B): NF4_G32 = 48 B packed nibbles (lo=even, hi=odd) + 3x2 B LE bf16 scales (3 groups of 32)
void decode_engram_row_bf16(const uint8_t *row, uint32_t mode, uint16_t out96_bf16[96]);
void encode_engram_row_nf4_g32(const uint16_t in96_bf16[96], uint8_t out54[54]);

class EngramLayerReader {
 public:
  EngramLayerReader();
  ~EngramLayerReader();

  EngramLayerReader(const EngramLayerReader &) = delete;
  EngramLayerReader &operator=(const EngramLayerReader &) = delete;
  EngramLayerReader(EngramLayerReader &&other) noexcept;
  EngramLayerReader &operator=(EngramLayerReader &&other) noexcept;

  static constexpr size_t kDefaultCacheBytesAuto = ~size_t{0};

  // pread_cache_bytes is honored ONLY when backend == EngramBackend::pread (0 bytes allocated in mmap mode).
  void open(const std::string &bin_path, const std::string &lut_path, int layer_idx_expected,
            const std::vector<int64_t> &head_vocab_sizes, const std::vector<int64_t> &head_offsets,
            const std::vector<int64_t> &hash_multipliers, int pad_id, EngramBackend backend,
            size_t pread_cache_bytes = kDefaultCacheBytesAuto);
  void close();

  bool is_open() const { return fd_ >= 0; }
  int layer_idx() const { return layer_idx_; }
  uint32_t mode() const { return mode_; }  // 1 = fp8_e4m3 (100B), 2 = int8 (100B), 3 = nf4_g32 (54B)
  int row_bytes() const { return row_bytes_; }
  uint64_t n_rows() const { return n_rows_; }
  int head_dim() const { return head_dim_; }
  int num_heads() const { return static_cast<int>(head_vocab_sizes_.size()); }
  EngramBackend backend() const { return backend_; }
  uint64_t total_bytes() const {
    return (file_bytes_ > 0) ? file_bytes_ : static_cast<uint64_t>(mm_len_);
  }

  // Compute exact 16 global flat row indices for one token given [tok_t, tok_tm1, tok_tm2].
  void hash_token(int32_t tok_t, int32_t tok_tm1, int32_t tok_tm2, int64_t out_flat_idx[16]) const;

  // Read & decode `n_indices` rows (each 96 bf16) into `out_bf16` ([n_indices * 96]).
  // Dispatches across a persistent worker pool (pread: n_indices >= 4, mmap: n_indices >= 32).
  void lookup_rows_bf16(const int64_t *flat_indices, int n_indices, uint16_t *out_bf16) const;
  void lookup_row_range_bf16(const int64_t *flat_indices, int i0, int i1, uint16_t *out_bf16) const;
  bool is_mlocked() const { return mlocked_; }
  bool has_pread_cache() const { return cache_ != nullptr; }
  EngramCacheStats cache_stats() const;
  void reset_cache_stats() const;

 private:
  friend class EngramStore;
  struct RowCache;
  void fetch_one_pread_bf16(int64_t flat_idx, uint16_t *dst96) const;

  int fd_ = -1;
  void *mm_ = nullptr;
  size_t mm_len_ = 0;
  uint64_t file_bytes_ = 0;
  bool mlocked_ = false;
  int layer_idx_ = -1;
  uint32_t mode_ = 1;
  uint64_t n_rows_ = 0;
  int head_dim_ = 96;
  int row_bytes_ = 100;
  int pad_id_ = 120002;
  EngramBackend backend_ = EngramBackend::mmap;

  std::vector<int32_t> lut_;
  std::vector<int64_t> head_vocab_sizes_;
  std::vector<int64_t> head_offsets_;
  std::vector<int64_t> hash_multipliers_;
  std::unique_ptr<RowCache> cache_;
};

class EngramStore {
 public:
  EngramStore();
  ~EngramStore();
  EngramStore(const EngramStore &) = delete;
  EngramStore &operator=(const EngramStore &) = delete;
  EngramStore(EngramStore &&) noexcept;
  EngramStore &operator=(EngramStore &&) noexcept;

  static constexpr size_t kCacheMbFromEnv = ~size_t{0};
  static constexpr uint64_t kMemAvailFromProc = ~uint64_t{0};

  void open(const std::string &engram_dir, EngramBackend backend = EngramBackend::mmap,
            size_t pread_cache_mb = kCacheMbFromEnv, bool auto_start_prefault = true,
            uint64_t mem_avail_override = kMemAvailFromProc);

  // Start polite background mmap prefaulting (MADV_WILLNEED + strided 4 KiB page touches) if enabled by
  // XEN_HY41_ENGRAM_PREFAULT and host MemAvailable headroom. Strictly a no-op returning false in pread mode
  // or when policy declines; 0 ms blocking on caller.
  bool start_prefault(uint64_t mem_avail_override = kMemAvailFromProc);
  // Cooperatively interrupt and join the background prefault thread (typically < 5 ms; owning-thread lifecycle).
  // Safe to call repeatedly.
  void stop_prefault() noexcept;
  // Wait for the background prefault thread to finish naturally (primarily for unit tests / benchmarks).
  void wait_prefault();
  bool prefault_started() const;
  bool prefault_done() const;
  uint64_t prefault_bytes_touched() const;
  bool is_open() const { return !layers_.empty(); }
  EngramBackend backend() const { return backend_; }
  bool is_mmap() const { return backend_ == EngramBackend::mmap; }
  uint64_t total_bytes() const {
    uint64_t sum = 0;
    for (const auto &lr : layers_) sum += lr.total_bytes();
    return sum;
  }
  EngramCacheStats cache_stats() const;
  bool all_mlocked() const {
    if (layers_.empty()) return false;
    for (const auto &lr : layers_) {
      if (!lr.is_mlocked()) return false;
    }
    return true;
  }
  const std::string &dir() const { return dir_; }

  // slot in 0..3 corresponding to 0-based layers {1, 11, 21, 31}
  const EngramLayerReader &layer(int slot) const { return layers_.at(static_cast<size_t>(slot)); }

  // Lookup all `rows` tokens for `slot` (0..3):
  //   tok_t[r], tok_tm1[r], tok_tm2[r] -> out_bf16 [rows * 16 * 96] (1536 bf16 per token).
  void lookup_batch_bf16(int slot, int rows, const int32_t *tok_t, const int32_t *tok_tm1, const int32_t *tok_tm2,
                         uint16_t *out_bf16) const;

  // Parallel multi-slot lookup across slots [slot_begin, slot_end) in ONE persistent-pool wave!
  // out_ptrs[s] must point to [rows * 16 * 96] uint16_t for every s in [slot_begin, slot_end).
  void lookup_slots_bf16(int slot_begin, int slot_end, int rows, const int32_t *tok_t, const int32_t *tok_tm1,
                         const int32_t *tok_tm2, uint16_t *const out_ptrs[4]) const;

  // Persistent background async prefetch (0 per-step thread spawns): overlaps Engram reads behind GPU layers!
  // Safe to call repeatedly: always pair with wait_async() before reading out_ptrs or reusing buffers.
  void start_async_slots(int slot_begin, int slot_end, int rows, const int32_t *tok_t, const int32_t *tok_tm1,
                         const int32_t *tok_tm2, uint16_t *const out_ptrs[4]);
  void wait_async();

  // Resolve Engram directory cleanly (explicit --engram-tables or sibling ../Engram-FP8 / ../engram-fp8).
  static std::string resolve_dir(const std::string &model_dir, const std::string &explicit_dir);
  // Lightweight metadata + stat probe for total table footprint across the 4 Engram layers (0 on error).
  static uint64_t probe_total_bytes(const std::string &engram_dir);

 private:
  struct AsyncState;
  struct PrefaultState;
  std::string dir_;
  EngramBackend backend_ = EngramBackend::mmap;
  std::vector<EngramLayerReader> layers_;
  std::unique_ptr<AsyncState> async_;
  // Declared LAST so C++ reverse member destruction joins prefault_ strictly BEFORE layers_ munmap()!
  std::unique_ptr<PrefaultState> prefault_;
};

}  // namespace xenithium::arch::hy41
