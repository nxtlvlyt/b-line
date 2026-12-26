#include "xenithium/arch/hy41/engram.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "xenithium/util/json.hpp"

namespace xenithium::arch::hy41 {

namespace {

constexpr size_t kHeaderSize = 64;
constexpr char kMagic[8] = {'H', 'Y', '4', '1', 'E', 'N', 'G', '1'};
constexpr size_t kDefaultEngramCacheMb = 256;
constexpr size_t kMaxEngramCacheMb = 65536;
constexpr uint64_t kEmptyRowTag = ~uint64_t{0};

inline uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline size_t fastrange64(uint64_t h, size_t n) noexcept {
  return static_cast<size_t>((static_cast<unsigned __int128>(h) * static_cast<unsigned __int128>(n)) >> 64);
}

// Intra-batch deduplication for pread batches: maps repeated flat_indices to their first position in [0, n)
// so each unique row issues at most one cache probe / ::pread syscall per batch.
struct DedupSlot {
  uint64_t key = kEmptyRowTag;
  int first_pos = -1;
};

struct DupPair {
  int dst = 0;
  int src = 0;
};

void dedup_batch_indices(const int64_t *flat_indices, int n, uint64_t n_rows,
                         std::vector<int> &uniq_pos, std::vector<DupPair> &dup_pairs) {
  uniq_pos.clear();
  dup_pairs.clear();
  if (n <= 0) return;
  size_t cap = 16;
  const size_t min_cap = static_cast<size_t>(n) * 2u;
  while (cap < min_cap) cap <<= 1u;

  std::array<DedupSlot, 256> stack_tab;
  std::vector<DedupSlot> heap_tab;
  DedupSlot *tab = nullptr;
  if (cap <= stack_tab.size()) {
    tab = stack_tab.data();
  } else {
    heap_tab.resize(cap);
    tab = heap_tab.data();
  }
  const size_t mask = cap - 1u;
  uniq_pos.reserve(static_cast<size_t>(n));

  for (int i = 0; i < n; ++i) {
    const int64_t r = flat_indices[i];
    if (r < 0 || static_cast<uint64_t>(r) >= n_rows) {
      throw std::out_of_range("hy41::EngramLayerReader: pread row index OOB");
    }
    const uint64_t key = static_cast<uint64_t>(r);
    size_t pos = static_cast<size_t>(splitmix64(key)) & mask;
    while (true) {
      if (tab[pos].key == key) {
        dup_pairs.push_back(DupPair{i, tab[pos].first_pos});
        break;
      }
      if (tab[pos].key == kEmptyRowTag) {
        tab[pos].key = key;
        tab[pos].first_pos = i;
        uniq_pos.push_back(i);
        break;
      }
      pos = (pos + 1u) & mask;
    }
  }
}

class EngramWorkerPool {
 public:
  explicit EngramWorkerPool(int n_workers = 16) {
    const unsigned hc = std::thread::hardware_concurrency();
    const int n = std::max(1, std::min(n_workers, hc > 0 ? static_cast<int>(hc) : 16));
    workers_.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      workers_.emplace_back([this]() { worker_loop(); });
    }
  }

  ~EngramWorkerPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (auto &t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  int size() const { return static_cast<int>(workers_.size()); }

  void run_parallel(int n_tasks, const std::function<void(int)> &fn) {
    if (n_tasks <= 0) return;
    if (n_tasks == 1) {
      fn(0);
      return;
    }
    std::lock_guard<std::mutex> run_lk(run_mu_);
    fn_ = &fn;
    n_tasks_ = n_tasks;
    next_task_.store(0, std::memory_order_relaxed);
    err_ = nullptr;
    const int n_use = std::min(n_tasks - 1, static_cast<int>(workers_.size()));
    {
      std::lock_guard<std::mutex> lk(mu_);
      active_workers_ = n_use;
      workers_to_wake_ = n_use;
      ++gen_;
    }
    cv_.notify_all();

    // Calling thread participates too!
    execute_tasks();

    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&]() { return active_workers_ == 0; });
    fn_ = nullptr;
    std::exception_ptr rethrow;
    {
      std::lock_guard<std::mutex> elk(err_mu_);
      rethrow = err_;
      err_ = nullptr;
    }
    if (rethrow) std::rethrow_exception(rethrow);
  }

 private:
  void execute_tasks() {
    while (true) {
      const int idx = next_task_.fetch_add(1, std::memory_order_relaxed);
      if (idx >= n_tasks_) break;
      try {
        (*fn_)(idx);
      } catch (...) {
        std::lock_guard<std::mutex> elk(err_mu_);
        if (!err_) err_ = std::current_exception();
      }
    }
  }

  void worker_loop() {
    uint64_t seen = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return stop_ || (gen_ != seen && workers_to_wake_ > 0); });
        if (stop_) return;
        seen = gen_;
        --workers_to_wake_;
      }
      execute_tasks();
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (--active_workers_ == 0) {
          done_cv_.notify_one();
        }
      }
    }
  }

  std::mutex run_mu_;
  std::mutex mu_;
  std::mutex err_mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::vector<std::thread> workers_;
  bool stop_ = false;
  uint64_t gen_ = 0;
  int workers_to_wake_ = 0;
  int active_workers_ = 0;
  const std::function<void(int)> *fn_ = nullptr;
  int n_tasks_ = 0;
  std::atomic<int> next_task_{0};
  std::exception_ptr err_;
};

EngramWorkerPool &shared_engram_pool() {
  static EngramWorkerPool pool([]() {
    const unsigned hc = std::thread::hardware_concurrency();
    const int n = (hc >= 64u) ? 32 : 16;
    return n;
  }());
  return pool;
}

int open_readonly_isolated_engram_fd(const std::string &path) {
  constexpr int kMinIsolatedFd = 256;
  const int raw_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (raw_fd < 0) return -1;
  if (raw_fd < kMinIsolatedFd) {
    const int hi_fd = ::fcntl(raw_fd, F_DUPFD_CLOEXEC, kMinIsolatedFd);
    if (hi_fd >= 0) {
      ::close(raw_fd);
      return hi_fd;
    }
  }
  return raw_fd;
}

uint64_t read_mem_available_bytes() {
  std::ifstream f("/proc/meminfo");
  std::string key;
  uint64_t kb = 0;
  std::string unit;
  while (f >> key >> kb >> unit) {
    if (key == "MemAvailable:") return kb * 1024ull;
  }
  return 0;
}

bool maybe_mlock_engram_region(void *m, size_t len, const std::string &bin_path) {
  const char *env = std::getenv("XEN_HY41_ENGRAM_MLOCK");
  bool force = false;
  if (env && *env) {
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
      return false;
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 || std::strcmp(env, "true") == 0) {
      force = true;
    }
  }
  struct rlimit rl {};
  const bool have_rl = (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0);
  const bool rl_ok = have_rl && (rl.rlim_cur == RLIM_INFINITY || rl.rlim_cur >= len);
  if (!force) {
    if (!rl_ok) return false;
    const uint64_t avail = read_mem_available_bytes();
    constexpr uint64_t kHeadroomBytes = uint64_t{32} * 1024 * 1024 * 1024;
    if (avail < static_cast<uint64_t>(len) + kHeadroomBytes) return false;
  }
#if defined(__linux__) && defined(MLOCK_ONFAULT)
  if (!force) {
    // Non-blocking MLOCK_ONFAULT: 0 ms startup cost, locks touched Engram pages in RAM so they never evict!
    return (::mlock2(m, len, MLOCK_ONFAULT) == 0);
  }
#else
  if (!force) return false;
#endif
  if (::mlock(m, len) == 0) {
    return true;
  }
  std::fprintf(stderr, "hy41::engram: warn: mlock(%.2f GiB) failed for %s (check RLIMIT_MEMLOCK)\n",
               static_cast<double>(len) / 1073741824.0, bin_path.c_str());
  return false;
}

uint32_t read_u32_le(const uint8_t *p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64_le(const uint8_t *p) {
  return static_cast<uint64_t>(read_u32_le(p)) | (static_cast<uint64_t>(read_u32_le(p + 4)) << 32);
}

float read_f32_le(const uint8_t *p) {
  uint32_t u = read_u32_le(p);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

const float *fp8_e4m3fn_table() {
  static const std::array<float, 256> tab = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      const int sign = (i >> 7) & 1;
      const int exp = (i >> 3) & 0xF;
      const int mant = i & 0x7;
      float val = 0.0f;
      if (exp == 0) {
        val = std::ldexp(static_cast<float>(mant), -9);
      } else if (exp == 15 && mant == 7) {
        val = std::nanf("");
      } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
      }
      t[static_cast<size_t>(i)] = sign ? -val : val;
    }
    return t;
  }();
  return tab.data();
}

inline int64_t floor_mod(int64_t a, int64_t m) {
  int64_t r = a % m;
  if (r < 0) r += m;
  return r;
}

}  // namespace

float fp8_e4m3fn_to_f32(uint8_t b) { return fp8_e4m3fn_table()[b]; }

uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    uint16_t h = static_cast<uint16_t>(u >> 16);
    if ((u & 0x007FFFFFu) != 0u && (h & 0x007Fu) == 0u) h |= 1u;
    return h;
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static constexpr float kNf4Lut[16] = {
    -1.0f,        -0.69619280f, -0.52507305f, -0.39491749f,
    -0.28444138f, -0.18477343f, -0.09105004f,  0.0f,
     0.07958030f,  0.16093020f,  0.24611230f,  0.33791524f,
     0.44070983f,  0.56261700f,  0.72295684f,  1.0f,
};

void encode_engram_row_nf4_g32(const uint16_t in96_bf16[96], uint8_t out54[54]) {
  for (int g = 0; g < 3; ++g) {
    float vals[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      vals[i] = bf16_to_f32(in96_bf16[g * 32 + i]);
      const float af = std::fabs(vals[i]);
      if (af > amax) amax = af;
    }
    const uint16_t sc_h = f32_to_bf16_rne(amax);
    const float sc = bf16_to_f32(sc_h);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    out54[48 + g * 2 + 0] = static_cast<uint8_t>(sc_h & 0xFFu);
    out54[48 + g * 2 + 1] = static_cast<uint8_t>((sc_h >> 8) & 0xFFu);
    for (int i = 0; i < 32; i += 2) {
      auto q_nf4 = [](float x) -> uint8_t {
        uint8_t best = 7u;
        float bd = std::fabs(x - kNf4Lut[7]);
        for (uint8_t idx = 0; idx < 16u; ++idx) {
          const float d = std::fabs(x - kNf4Lut[idx]);
          if (d < bd) { bd = d; best = idx; }
        }
        return best;
      };
      const uint8_t lo = (sc > 0.0f) ? q_nf4(vals[i + 0] * inv) : 7u;
      const uint8_t hi = (sc > 0.0f) ? q_nf4(vals[i + 1] * inv) : 7u;
      out54[g * 16 + (i >> 1)] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
  }
}

void decode_engram_row_bf16(const uint8_t *row, uint32_t mode, uint16_t out96_bf16[96]) {
  if (mode == 3) {
    // mode == 3: NF4_G32 (54 B/row: 48 B packed nibbles + 3x2 B LE bf16 group scales)
    for (int g = 0; g < 3; ++g) {
      const uint16_t sc_h = static_cast<uint16_t>(row[48 + g * 2 + 0]) |
                            (static_cast<uint16_t>(row[48 + g * 2 + 1]) << 8);
      const float sc = bf16_to_f32(sc_h);
      const uint8_t *pk = row + g * 16;
      uint16_t *dst = out96_bf16 + g * 32;
      for (int i = 0; i < 16; ++i) {
        const uint8_t b = pk[i];
        dst[2 * i + 0] = f32_to_bf16_rne(kNf4Lut[b & 0x0Fu] * sc);
        dst[2 * i + 1] = f32_to_bf16_rne(kNf4Lut[(b >> 4) & 0x0Fu] * sc);
      }
    }
    return;
  }
  const float scale_f32 = read_f32_le(row + 96);
  if (mode == 1) {
    // Bit-exact match to upstream `_fp8_round_trip`:
    //   q.to(bf16) * scale.to(bf16) -> bf16
    const float *tab = fp8_e4m3fn_table();
    const float scale_bf16 = bf16_to_f32(f32_to_bf16_rne(scale_f32));
    for (int i = 0; i < 96; ++i) {
      const float q_bf16 = bf16_to_f32(f32_to_bf16_rne(tab[row[i]]));
      out96_bf16[i] = f32_to_bf16_rne(q_bf16 * scale_bf16);
    }
  } else {
    // mode == 2: symmetric int8
    for (int i = 0; i < 96; ++i) {
      const float q = static_cast<float>(static_cast<int8_t>(row[i]));
      out96_bf16[i] = f32_to_bf16_rne(q * scale_f32);
    }
  }
}

size_t parse_engram_cache_mb_env(const char *env) {
  if (!env) return kDefaultEngramCacheMb;
  std::string s(env);
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  s = s.substr(b, e - b);
  if (s.empty()) return kDefaultEngramCacheMb;
  std::string lo = s;
  for (char &ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (lo == "0" || lo == "off" || lo == "false" || lo == "no") return 0;
  char *end = nullptr;
  const unsigned long long val = std::strtoull(s.c_str(), &end, 10);
  if (end == s.c_str() || *end != '\0' || s[0] == '-') return kDefaultEngramCacheMb;
  return static_cast<size_t>(std::min<unsigned long long>(val, static_cast<unsigned long long>(kMaxEngramCacheMb)));
}

// 2-way set-associative decoded BF16 [96] row cache for EngramBackend::pread.
// Indexed by SplitMix64 + Lemire fastrange64, protected by 256 cache-line-aligned striped mutexes.
// Callers NEVER hold a stripe mutex across ::pread(), preserving full concurrent NVMe queue depth.
struct EngramLayerReader::RowCache {
  static constexpr size_t kNumStripes = 256;

  struct CacheSet {
    uint64_t tags[2] = {kEmptyRowTag, kEmptyRowTag};
    uint16_t rows[2][96];
    uint8_t lru = 0;  // victim way (0 or 1)
  };

  struct alignas(64) StripeLock {
    std::mutex mu;
  };

  explicit RowCache(size_t budget_bytes) {
    const size_t n = budget_bytes / sizeof(CacheSet);
    if (n > 0) {
      sets_.resize(n);
      n_sets_ = n;
    }
  }

  bool active() const noexcept { return n_sets_ > 0; }
  size_t capacity_rows() const noexcept { return n_sets_ * 2u; }
  size_t bytes() const noexcept { return n_sets_ * sizeof(CacheSet); }

  bool try_get(uint64_t row_idx, uint16_t out96[96]) {
    if (n_sets_ == 0) return false;
    const size_t sidx = fastrange64(splitmix64(row_idx), n_sets_);
    std::lock_guard<std::mutex> lk(stripes_[sidx & (kNumStripes - 1u)].mu);
    CacheSet &set = sets_[sidx];
    if (set.tags[0] == row_idx) {
      std::memcpy(out96, set.rows[0], 96u * sizeof(uint16_t));
      set.lru = 1u;
      hits_.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
    if (set.tags[1] == row_idx) {
      std::memcpy(out96, set.rows[1], 96u * sizeof(uint16_t));
      set.lru = 0u;
      hits_.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
    return false;
  }

  void record_miss_and_put(uint64_t row_idx, const uint16_t in96[96]) {
    misses_.fetch_add(1, std::memory_order_relaxed);
    pread_calls_.fetch_add(1, std::memory_order_relaxed);
    if (n_sets_ == 0) return;
    const size_t sidx = fastrange64(splitmix64(row_idx), n_sets_);
    std::lock_guard<std::mutex> lk(stripes_[sidx & (kNumStripes - 1u)].mu);
    CacheSet &set = sets_[sidx];
    if (set.tags[0] == row_idx) {
      set.lru = 1u;
      return;
    }
    if (set.tags[1] == row_idx) {
      set.lru = 0u;
      return;
    }
    const uint8_t v = set.lru & 1u;
    set.tags[v] = row_idx;
    std::memcpy(set.rows[v], in96, 96u * sizeof(uint16_t));
    set.lru = static_cast<uint8_t>(1u - v);
  }

  void add_dedup_hits(uint64_t n) noexcept {
    dedup_hits_.fetch_add(n, std::memory_order_relaxed);
  }

  EngramCacheStats stats() const noexcept {
    EngramCacheStats st;
    st.hits = hits_.load(std::memory_order_relaxed);
    st.misses = misses_.load(std::memory_order_relaxed);
    st.dedup_hits = dedup_hits_.load(std::memory_order_relaxed);
    st.pread_calls = pread_calls_.load(std::memory_order_relaxed);
    st.capacity_rows = capacity_rows();
    st.bytes = bytes();
    return st;
  }

  void reset_stats() noexcept {
    hits_.store(0, std::memory_order_relaxed);
    misses_.store(0, std::memory_order_relaxed);
    dedup_hits_.store(0, std::memory_order_relaxed);
    pread_calls_.store(0, std::memory_order_relaxed);
  }

 private:
  std::vector<CacheSet> sets_;
  size_t n_sets_ = 0;
  std::array<StripeLock, kNumStripes> stripes_;
  std::atomic<uint64_t> hits_{0};
  std::atomic<uint64_t> misses_{0};
  std::atomic<uint64_t> dedup_hits_{0};
  std::atomic<uint64_t> pread_calls_{0};
};

EngramLayerReader::EngramLayerReader() = default;
EngramLayerReader::~EngramLayerReader() { close(); }

EngramLayerReader::EngramLayerReader(EngramLayerReader &&o) noexcept
    : fd_(o.fd_),
      mm_(o.mm_),
      mm_len_(o.mm_len_),
      file_bytes_(o.file_bytes_),
      mlocked_(o.mlocked_),
      layer_idx_(o.layer_idx_),
      mode_(o.mode_),
      n_rows_(o.n_rows_),
      head_dim_(o.head_dim_),
      row_bytes_(o.row_bytes_),
      pad_id_(o.pad_id_),
      backend_(o.backend_),
      lut_(std::move(o.lut_)),
      head_vocab_sizes_(std::move(o.head_vocab_sizes_)),
      head_offsets_(std::move(o.head_offsets_)),
      hash_multipliers_(std::move(o.hash_multipliers_)),
      cache_(std::move(o.cache_)) {
  o.fd_ = -1;
  o.mm_ = nullptr;
  o.mm_len_ = 0;
  o.file_bytes_ = 0;
  o.mlocked_ = false;
}

EngramLayerReader &EngramLayerReader::operator=(EngramLayerReader &&o) noexcept {
  if (this != &o) {
    close();
    fd_ = o.fd_;
    mm_ = o.mm_;
    mm_len_ = o.mm_len_;
    file_bytes_ = o.file_bytes_;
    mlocked_ = o.mlocked_;
    layer_idx_ = o.layer_idx_;
    mode_ = o.mode_;
    n_rows_ = o.n_rows_;
    head_dim_ = o.head_dim_;
    row_bytes_ = o.row_bytes_;
    pad_id_ = o.pad_id_;
    backend_ = o.backend_;
    lut_ = std::move(o.lut_);
    head_vocab_sizes_ = std::move(o.head_vocab_sizes_);
    head_offsets_ = std::move(o.head_offsets_);
    hash_multipliers_ = std::move(o.hash_multipliers_);
    cache_ = std::move(o.cache_);
    o.fd_ = -1;
    o.mm_ = nullptr;
    o.mm_len_ = 0;
    o.file_bytes_ = 0;
    o.mlocked_ = false;
  }
  return *this;
}

void EngramLayerReader::close() {
  cache_.reset();
  if (mm_ != nullptr && mm_ != MAP_FAILED) {
    if (mlocked_) ::munlock(mm_, mm_len_);
    ::munmap(mm_, mm_len_);
  }
  mm_ = nullptr;
  mm_len_ = 0;
  file_bytes_ = 0;
  mlocked_ = false;
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

void EngramLayerReader::open(const std::string &bin_path, const std::string &lut_path, int layer_idx_expected,
                             const std::vector<int64_t> &head_vocab_sizes, const std::vector<int64_t> &head_offsets,
                             const std::vector<int64_t> &hash_multipliers, int pad_id, EngramBackend backend,
                             size_t pread_cache_bytes) {
  close();
  if (head_vocab_sizes.size() != 16 || head_offsets.size() != 16 || hash_multipliers.size() != 3) {
    throw std::invalid_argument("hy41::EngramLayerReader: expected 16 heads and 3 hash multipliers");
  }

  // Load little-endian int32 lookup table
  {
    std::ifstream lf(lut_path, std::ios::binary | std::ios::ate);
    if (!lf) throw std::runtime_error("hy41::EngramLayerReader: cannot open lookup table " + lut_path);
    const std::streamsize sz = lf.tellg();
    if (sz <= 0 || (sz % 4) != 0) throw std::runtime_error("hy41::EngramLayerReader: bad LUT size " + lut_path);
    lf.seekg(0, std::ios::beg);
    lut_.resize(static_cast<size_t>(sz / 4));
    if (!lf.read(reinterpret_cast<char *>(lut_.data()), sz)) {
      throw std::runtime_error("hy41::EngramLayerReader: short read on LUT " + lut_path);
    }
    if (pad_id < 0 || pad_id >= static_cast<int>(lut_.size())) {
      throw std::runtime_error("hy41::EngramLayerReader: pad_id OOB for LUT");
    }
    for (int32_t v : lut_) {
      if (v < 0) throw std::runtime_error("hy41::EngramLayerReader: negative entry in LUT");
    }
  }

  fd_ = open_readonly_isolated_engram_fd(bin_path);
  if (fd_ < 0) throw std::runtime_error("hy41::EngramLayerReader: cannot open " + bin_path);

  try {
    uint8_t hdr[kHeaderSize];
    if (::pread(fd_, hdr, kHeaderSize, 0) != static_cast<ssize_t>(kHeaderSize)) {
      throw std::runtime_error("hy41::EngramLayerReader: truncated header in " + bin_path);
    }
    if (std::memcmp(hdr, kMagic, 8) != 0) {
      throw std::runtime_error("hy41::EngramLayerReader: bad magic in " + bin_path);
    }
    const uint32_t ver = read_u32_le(hdr + 8);
    const uint32_t mode = read_u32_le(hdr + 12);
    const uint32_t lid = read_u32_le(hdr + 16);
    const uint64_t n_rows = read_u64_le(hdr + 20);
    const uint32_t hdim = read_u32_le(hdr + 28);
    const uint32_t rbytes = read_u32_le(hdr + 32);
    const bool valid_mode = ((mode == 1 || mode == 2) && rbytes == 100) || (mode == 3 && rbytes == 54);
    if (ver != 1 || !valid_mode || hdim != 96) {
      throw std::runtime_error("hy41::EngramLayerReader: unsupported header fields in " + bin_path);
    }
    if (layer_idx_expected >= 0 && static_cast<int>(lid) != layer_idx_expected) {
      throw std::runtime_error("hy41::EngramLayerReader: layer_idx mismatch in " + bin_path);
    }

    struct stat st {};
    if (::fstat(fd_, &st) != 0) throw std::runtime_error("hy41::EngramLayerReader: fstat failed on " + bin_path);
    if (n_rows > (std::numeric_limits<uint64_t>::max() - kHeaderSize) / static_cast<uint64_t>(rbytes)) {
      throw std::runtime_error("hy41::EngramLayerReader: n_rows overflow in " + bin_path);
    }
    const uint64_t expected_sz = kHeaderSize + n_rows * static_cast<uint64_t>(rbytes);
    if (static_cast<uint64_t>(st.st_size) != expected_sz) {
      throw std::runtime_error("hy41::EngramLayerReader: file size mismatch in " + bin_path);
    }

    // Validate head offsets + vocab sizes fit within n_rows (unsigned overflow-safe)
    for (size_t i = 0; i < 16; ++i) {
      if (head_vocab_sizes[i] <= 0 || head_offsets[i] < 0 ||
          static_cast<uint64_t>(head_offsets[i]) > n_rows ||
          static_cast<uint64_t>(head_vocab_sizes[i]) > n_rows - static_cast<uint64_t>(head_offsets[i])) {
        throw std::runtime_error("hy41::EngramLayerReader: head_vocab_sizes/offsets exceed n_rows");
      }
    }

    if (backend == EngramBackend::mmap) {
      void *m = ::mmap(nullptr, static_cast<size_t>(expected_sz), PROT_READ, MAP_PRIVATE, fd_, 0);
      if (m == MAP_FAILED) throw std::runtime_error("hy41::EngramLayerReader: mmap failed on " + bin_path);
      ::madvise(m, static_cast<size_t>(expected_sz), MADV_RANDOM);
#ifdef MADV_NOHUGEPAGE
      // Keep 4 KB page faults on random 100-byte Engram lookups (avoids 512x 2 MB THP read amplification!)
      ::madvise(m, static_cast<size_t>(expected_sz), MADV_NOHUGEPAGE);
#endif
      mm_ = m;
      mm_len_ = static_cast<size_t>(expected_sz);
      mlocked_ = maybe_mlock_engram_region(m, mm_len_, bin_path);
    } else {
      size_t budget = pread_cache_bytes;
      if (budget == kDefaultCacheBytesAuto) {
        const size_t total_mb = parse_engram_cache_mb_env(std::getenv("XEN_HY41_ENGRAM_CACHE_MB"));
        budget = (total_mb * 1024ull * 1024ull) / 4ull;
      }
      if (budget >= sizeof(RowCache::CacheSet)) {
        auto rc = std::make_unique<RowCache>(budget);
        if (rc->active()) cache_ = std::move(rc);
      }
    }

    layer_idx_ = static_cast<int>(lid);
    mode_ = mode;
    file_bytes_ = static_cast<uint64_t>(expected_sz);
    n_rows_ = n_rows;
    head_dim_ = static_cast<int>(hdim);
    row_bytes_ = static_cast<int>(rbytes);
    pad_id_ = pad_id;
    backend_ = backend;
    head_vocab_sizes_ = head_vocab_sizes;
    head_offsets_ = head_offsets;
    hash_multipliers_ = hash_multipliers;
  } catch (...) {
    close();
    throw;
  }
}

void EngramLayerReader::hash_token(int32_t tok_t, int32_t tok_tm1, int32_t tok_tm2, int64_t out_flat_idx[16]) const {
  const int tsize = static_cast<int>(lut_.size());
  auto map_tok = [&](int32_t tid) -> int64_t {
    if (tid < 0 || tid >= tsize) return static_cast<int64_t>(lut_[static_cast<size_t>(pad_id_)]);
    return static_cast<int64_t>(lut_[static_cast<size_t>(tid)]);
  };
  const int64_t m0 = map_tok(tok_t) * hash_multipliers_[0];
  const int64_t m1 = map_tok(tok_tm1) * hash_multipliers_[1];
  const int64_t m2 = map_tok(tok_tm2) * hash_multipliers_[2];
  const int64_t mix2 = m0 ^ m1;
  const int64_t mix3 = mix2 ^ m2;
  for (int h = 0; h < 8; ++h) {
    out_flat_idx[h] = head_offsets_[static_cast<size_t>(h)] + floor_mod(mix2, head_vocab_sizes_[static_cast<size_t>(h)]);
  }
  for (int h = 8; h < 16; ++h) {
    out_flat_idx[h] = head_offsets_[static_cast<size_t>(h)] + floor_mod(mix3, head_vocab_sizes_[static_cast<size_t>(h)]);
  }
}

void EngramLayerReader::lookup_row_range_bf16(const int64_t *flat_indices, int i0, int i1, uint16_t *out_bf16) const {
  if (i0 >= i1) return;
  const size_t rb = static_cast<size_t>(row_bytes_);
  if (backend_ == EngramBackend::mmap && mm_ != nullptr) {
    const uint8_t *base = static_cast<const uint8_t *>(mm_);
    for (int i = i0; i < i1; ++i) {
      if (i + 8 < i1) {
        const int64_t rp = flat_indices[i + 8];
        if (rp >= 0 && static_cast<uint64_t>(rp) < n_rows_) {
          __builtin_prefetch(base + kHeaderSize + static_cast<size_t>(rp) * rb, 0, 0);
        }
      }
      const int64_t r = flat_indices[i];
      if (r < 0 || static_cast<uint64_t>(r) >= n_rows_) {
        throw std::out_of_range("hy41::EngramLayerReader: mmap row index OOB");
      }
      decode_engram_row_bf16(base + kHeaderSize + static_cast<size_t>(r) * rb, mode_, out_bf16 + static_cast<size_t>(i) * 96u);
    }
    return;
  }
  for (int i = i0; i < i1; ++i) {
    fetch_one_pread_bf16(flat_indices[i], out_bf16 + static_cast<size_t>(i) * 96u);
  }
}

void EngramLayerReader::fetch_one_pread_bf16(int64_t r, uint16_t *dst96) const {
  if (r < 0 || static_cast<uint64_t>(r) >= n_rows_) {
    throw std::out_of_range("hy41::EngramLayerReader: pread row index OOB");
  }
  const uint64_t ur = static_cast<uint64_t>(r);
  if (cache_ != nullptr && cache_->try_get(ur, dst96)) {
    return;
  }
  uint8_t row[100];
  const size_t rb = static_cast<size_t>(row_bytes_);
  const off_t off = static_cast<off_t>(kHeaderSize + ur * static_cast<uint64_t>(rb));
  const ssize_t got = ::pread(fd_, row, rb, off);
  if (got != static_cast<ssize_t>(rb)) throw std::runtime_error("hy41::EngramLayerReader: short pread");
  decode_engram_row_bf16(row, mode_, dst96);
  if (cache_ != nullptr) {
    cache_->record_miss_and_put(ur, dst96);
  }
}

EngramCacheStats EngramLayerReader::cache_stats() const {
  return cache_ ? cache_->stats() : EngramCacheStats{};
}

void EngramLayerReader::reset_cache_stats() const {
  if (cache_) cache_->reset_stats();
}

void EngramLayerReader::lookup_rows_bf16(const int64_t *flat_indices, int n_indices, uint16_t *out_bf16) const {
  if (n_indices <= 0) return;
  const bool is_mmap = (backend_ == EngramBackend::mmap && mm_ != nullptr);
  if (!is_mmap && cache_ != nullptr && n_indices > 1) {
    std::vector<int> uniq_pos;
    std::vector<DupPair> dup_pairs;
    dedup_batch_indices(flat_indices, n_indices, n_rows_, uniq_pos, dup_pairs);
    if (!dup_pairs.empty()) {
      cache_->add_dedup_hits(static_cast<uint64_t>(dup_pairs.size()));
    }
    const int n_uniq = static_cast<int>(uniq_pos.size());
    if (n_uniq < 4) {
      for (int u = 0; u < n_uniq; ++u) {
        const int pos = uniq_pos[static_cast<size_t>(u)];
        fetch_one_pread_bf16(flat_indices[pos], out_bf16 + static_cast<size_t>(pos) * 96u);
      }
    } else {
      auto &pool = shared_engram_pool();
      const int n_chunks = std::max(1, std::min(pool.size() + 1, n_uniq));
      pool.run_parallel(n_chunks, [&](int t) {
        const int u0 = (n_uniq * t) / n_chunks;
        const int u1 = (n_uniq * (t + 1)) / n_chunks;
        for (int u = u0; u < u1; ++u) {
          const int pos = uniq_pos[static_cast<size_t>(u)];
          fetch_one_pread_bf16(flat_indices[pos], out_bf16 + static_cast<size_t>(pos) * 96u);
        }
      });
    }
    for (const DupPair &dp : dup_pairs) {
      std::memcpy(out_bf16 + static_cast<size_t>(dp.dst) * 96u,
                  out_bf16 + static_cast<size_t>(dp.src) * 96u, 96u * sizeof(uint16_t));
    }
    return;
  }
  const int par_thresh = is_mmap ? 32 : 4;
  if (n_indices < par_thresh) {
    lookup_row_range_bf16(flat_indices, 0, n_indices, out_bf16);
    return;
  }
  auto &pool = shared_engram_pool();
  const int max_chunks = std::min(pool.size() + 1, is_mmap ? ((n_indices + 15) / 16) : n_indices);
  const int n_chunks = std::max(1, max_chunks);
  pool.run_parallel(n_chunks, [&](int t) {
    const int i0 = (n_indices * t) / n_chunks;
    const int i1 = (n_indices * (t + 1)) / n_chunks;
    lookup_row_range_bf16(flat_indices, i0, i1, out_bf16);
  });
}

EngramPrefaultMode parse_engram_prefault_env(const char *env) {
  if (!env || !env[0]) return EngramPrefaultMode::auto_mode;
  std::string s;
  for (const char *p = env; *p; ++p) {
    if (!std::isspace(static_cast<unsigned char>(*p))) {
      s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
  }
  if (s.empty() || s == "auto") return EngramPrefaultMode::auto_mode;
  if (s == "0" || s == "off" || s == "false" || s == "no") return EngramPrefaultMode::off;
  if (s == "1" || s == "on" || s == "true" || s == "yes") return EngramPrefaultMode::on;
  return EngramPrefaultMode::auto_mode;
}

bool should_prefault_engram(EngramBackend backend, EngramPrefaultMode mode,
                            uint64_t total_bytes, uint64_t mem_avail_bytes,
                            uint64_t headroom_bytes) {
  if (backend != EngramBackend::mmap || total_bytes == 0) return false;
  if (mode == EngramPrefaultMode::off) return false;
  if (mode == EngramPrefaultMode::on) return true;
  if (mem_avail_bytes < headroom_bytes) return false;
  return (mem_avail_bytes - headroom_bytes) >= total_bytes;
}

struct EngramStore::PrefaultState {
  struct Region {
    const uint8_t *base = nullptr;
    size_t len = 0;
  };
  std::vector<Region> regions;
  std::atomic<bool> stop{false};
  std::atomic<bool> done{false};
  std::atomic<uint64_t> bytes_touched{0};
  std::thread thr;

  PrefaultState(std::vector<Region> regs, double total_gib, const char *mode_label, double avail_gib)
      : regions(std::move(regs)) {
    thr = std::thread([this, total_gib, mode_label, avail_gib]() {
      const size_t page_sz = []() -> size_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0) ? static_cast<size_t>(ps) : size_t{4096};
      }();
      // 2 MiB pipelined chunks: MADV_WILLNEED lookahead + Linux 5.14+ MADV_POPULATE_READ (~6-10 GiB/s,
      // batching 512 page faults into one kernel call with ~0.3-0.6 ms/chunk so ~EngramStore() joins in < 2 ms!),
      // falling back cleanly to 4 KiB strided volatile touches on older kernels returning EINVAL/ENOSYS.
      constexpr size_t kChunkBytes = size_t{2} * 1024 * 1024;
      constexpr size_t kStopCheckPages = 64;
      constexpr size_t kYieldEveryChunks = 8;  // yield politely every 16 MiB
#if defined(__linux__)
#ifndef MADV_POPULATE_READ
      constexpr int kMadvPopulateRead = 22;
#else
      constexpr int kMadvPopulateRead = MADV_POPULATE_READ;
#endif
      bool use_populate_read = true;
#else
      bool use_populate_read = false;
#endif
      uint64_t sink = 0;
      const auto t0 = std::chrono::steady_clock::now();
      bool aborted = false;
      size_t chunks_done = 0;

      for (const auto &reg : regions) {
        if (stop.load(std::memory_order_relaxed)) {
          aborted = true;
          break;
        }
        if (!reg.base || reg.len == 0) continue;

        size_t off = 0;
        const size_t first_len = std::min(kChunkBytes, reg.len);
        (void)::madvise(const_cast<uint8_t *>(reg.base), first_len, MADV_WILLNEED);

        while (off < reg.len) {
          if (stop.load(std::memory_order_relaxed)) {
            aborted = true;
            break;
          }
          const size_t chunk = std::min(kChunkBytes, reg.len - off);
          const size_t next_off = off + chunk;
          if (next_off < reg.len) {
            const size_t next_len = std::min(kChunkBytes, reg.len - next_off);
            (void)::madvise(const_cast<uint8_t *>(reg.base + next_off), next_len, MADV_WILLNEED);
          }
          bool populated = false;
#if defined(__linux__)
          if (use_populate_read) {
            if (::madvise(const_cast<uint8_t *>(reg.base + off), chunk, kMadvPopulateRead) == 0) {
              populated = true;
            } else {
              use_populate_read = false;  // Older kernel (< 5.14) or unsupported VMA: fall back cleanly.
            }
          }
#endif
          if (!populated) {
            const volatile uint8_t *vp = reg.base + off;
            size_t pages_since_check = 0;
            size_t pos = 0;
            for (; pos < chunk; pos += page_sz) {
              sink += vp[pos];
              ++pages_since_check;
              if (pages_since_check >= kStopCheckPages) {
                pages_since_check = 0;
                if (stop.load(std::memory_order_relaxed)) {
                  aborted = true;
                  break;
                }
              }
            }
            if (aborted) {
              bytes_touched.fetch_add(pos, std::memory_order_relaxed);
              break;
            }
            if (chunk > 0 && ((chunk - 1) % page_sz) != 0) {
              sink += vp[chunk - 1];
            }
          }
          bytes_touched.fetch_add(chunk, std::memory_order_relaxed);
          off += chunk;
          if ((++chunks_done % kYieldEveryChunks) == 0) {
            std::this_thread::yield();
          }
        }
        if (aborted) break;
      }

      static std::atomic<uint64_t> g_engram_prefault_sink{0};
      g_engram_prefault_sink.fetch_xor(sink, std::memory_order_relaxed);
      done.store(true, std::memory_order_release);
      if (!aborted && total_gib >= 0.1) {
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double gbps = (sec > 1e-6) ? (total_gib / sec) : 0.0;
        std::fprintf(stderr,
                     "hy41: Engram mmap background prefault done (%.2f GiB in %.2fs, %.2f GiB/s; mode=%s, MemAvail=%.1f GiB)\n",
                     total_gib, sec, gbps, mode_label, avail_gib);
      }
    });
  }

  ~PrefaultState() {
    stop.store(true, std::memory_order_relaxed);
    if (thr.joinable()) thr.join();
  }
};

void EngramStore::open(const std::string &engram_dir, EngramBackend backend, size_t pread_cache_mb,
                       bool auto_start_prefault, uint64_t mem_avail_override) {
  prefault_.reset();
  wait_async();
  namespace fs = std::filesystem;
  const fs::path meta_p = fs::path(engram_dir) / "engram_meta.json";
  std::ifstream mf(meta_p, std::ios::binary);
  if (!mf) throw std::runtime_error("hy41::EngramStore: cannot open " + meta_p.string());
  std::ostringstream ss;
  ss << mf.rdbuf();
  json::Value root;
  if (!json::parse(ss.str(), root) || !root.is_object()) {
    throw std::runtime_error("hy41::EngramStore: invalid JSON in " + meta_p.string());
  }
  const int pad_id = root.get("engram_pad_id") && root.get("engram_pad_id")->is_number()
                         ? static_cast<int>(root.get("engram_pad_id")->num)
                         : 120002;
  const json::Value *layers_obj = root.get_object("layers");
  if (!layers_obj) throw std::runtime_error("hy41::EngramStore: missing 'layers' in engram_meta.json");

  size_t per_layer_cache_bytes = 0;
  if (backend == EngramBackend::pread) {
    const size_t total_mb = (pread_cache_mb != kCacheMbFromEnv)
                                ? std::min<size_t>(pread_cache_mb, kMaxEngramCacheMb)
                                : parse_engram_cache_mb_env(std::getenv("XEN_HY41_ENGRAM_CACHE_MB"));
    per_layer_cache_bytes = (total_mb * 1024ull * 1024ull) / 4ull;
  }

  static constexpr int kLayerIds[4] = {1, 11, 21, 31};
  layers_.clear();
  layers_.resize(4);
  for (int slot = 0; slot < 4; ++slot) {
    const std::string key = std::to_string(kLayerIds[slot]);
    const json::Value *lo = layers_obj->get_object(key.c_str());
    if (!lo) throw std::runtime_error("hy41::EngramStore: missing layer " + key + " in engram_meta.json");
    const std::string *fn = lo->get_string("file");
    const std::string *lfn = lo->get_string("lookup_table_file");
    if (!fn || !lfn) throw std::runtime_error("hy41::EngramStore: missing file/lookup_table_file for layer " + key);

    auto read_i64_arr = [&](const char *k) -> std::vector<int64_t> {
      const json::Value *a = lo->get_array(k);
      if (!a) throw std::runtime_error(std::string("hy41::EngramStore: missing ") + k);
      std::vector<int64_t> out;
      out.reserve(a->arr.size());
      for (const auto &v : a->arr) out.push_back(static_cast<int64_t>(v.num));
      return out;
    };
    const auto hvs = read_i64_arr("head_vocab_sizes");
    const auto offs = read_i64_arr("head_offsets");
    const auto mults = read_i64_arr("hash_multipliers");

    layers_[static_cast<size_t>(slot)].open(
        (fs::path(engram_dir) / *fn).string(),
        (fs::path(engram_dir) / *lfn).string(),
        kLayerIds[slot], hvs, offs, mults, pad_id, backend, per_layer_cache_bytes);
  }
  dir_ = engram_dir;
  backend_ = backend;
  if (backend == EngramBackend::pread) {
    const EngramCacheStats st = cache_stats();
    if (st.capacity_rows > 0) {
      std::fprintf(stderr, "hy41: Engram pread RowCache: %.1f MiB (%zu rows across 4 layers, 2-way SplitMix64, 0 B VRAM)\n",
                   static_cast<double>(st.bytes) / (1024.0 * 1024.0), st.capacity_rows);
    } else {
      std::fprintf(stderr, "hy41: Engram pread RowCache: disabled (XEN_HY41_ENGRAM_CACHE_MB=0)\n");
    }
  } else if (auto_start_prefault) {
    (void)start_prefault(mem_avail_override);
  }
}

bool EngramStore::start_prefault(uint64_t mem_avail_override) {
  if (prefault_) return true;
  if (backend_ != EngramBackend::mmap || layers_.empty()) return false;
  const EngramPrefaultMode mode = parse_engram_prefault_env(std::getenv("XEN_HY41_ENGRAM_PREFAULT"));
  const uint64_t total_b = total_bytes();
  const uint64_t avail_b = (mem_avail_override != kMemAvailFromProc) ? mem_avail_override : read_mem_available_bytes();
  if (!should_prefault_engram(backend_, mode, total_b, avail_b)) return false;

  std::vector<PrefaultState::Region> regs;
  regs.reserve(layers_.size());
  for (const auto &lr : layers_) {
    if (lr.mm_ && lr.mm_len_ > 0) {
      regs.push_back({static_cast<const uint8_t *>(lr.mm_), lr.mm_len_});
    }
  }
  if (regs.empty()) return false;

  const double total_gib = static_cast<double>(total_b) / 1073741824.0;
  const double avail_gib = static_cast<double>(avail_b) / 1073741824.0;
  const char *mode_lbl = (mode == EngramPrefaultMode::on) ? "on" : "auto";
  if (total_gib >= 0.1) {
    std::fprintf(stderr,
                 "hy41: Engram mmap background prefault started (%.2f GiB, mode=%s, MemAvail=%.1f GiB; 0 ms boot stall)\n",
                 total_gib, mode_lbl, avail_gib);
  }
  prefault_ = std::make_unique<PrefaultState>(std::move(regs), total_gib, mode_lbl, avail_gib);
  return true;
}

void EngramStore::stop_prefault() noexcept {
  if (!prefault_) return;
  prefault_->stop.store(true, std::memory_order_relaxed);
  if (prefault_->thr.joinable()) {
    try { prefault_->thr.join(); } catch (...) {}
  }
  prefault_.reset();
}

void EngramStore::wait_prefault() {
  if (!prefault_) return;
  if (prefault_->thr.joinable()) prefault_->thr.join();
}

bool EngramStore::prefault_started() const { return prefault_ != nullptr; }

bool EngramStore::prefault_done() const {
  return prefault_ ? prefault_->done.load(std::memory_order_acquire) : false;
}

uint64_t EngramStore::prefault_bytes_touched() const {
  return prefault_ ? prefault_->bytes_touched.load(std::memory_order_relaxed) : 0u;
}

EngramCacheStats EngramStore::cache_stats() const {
  EngramCacheStats sum;
  for (const auto &lr : layers_) {
    const EngramCacheStats s = lr.cache_stats();
    sum.hits += s.hits;
    sum.misses += s.misses;
    sum.dedup_hits += s.dedup_hits;
    sum.pread_calls += s.pread_calls;
    sum.capacity_rows += s.capacity_rows;
    sum.bytes += s.bytes;
  }
  return sum;
}

struct EngramStore::AsyncState {
  std::mutex mu;
  std::condition_variable cv_start;
  std::condition_variable cv_done;
  std::thread thr;
  bool stop = false;
  bool busy = false;
  const EngramStore *owner = nullptr;
  int slot_begin = 0;
  int slot_end = 0;
  int rows = 0;
  std::vector<int32_t> tok_t;
  std::vector<int32_t> tok_tm1;
  std::vector<int32_t> tok_tm2;
  uint16_t *out_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
  std::exception_ptr err;

  AsyncState() {
    thr = std::thread([this]() {
      while (true) {
        {
          std::unique_lock<std::mutex> lk(mu);
          cv_start.wait(lk, [&]() { return stop || busy; });
          if (stop) return;
        }
        std::exception_ptr ep;
        try {
          owner->lookup_slots_bf16(slot_begin, slot_end, rows, tok_t.data(), tok_tm1.data(), tok_tm2.data(), out_ptrs);
        } catch (...) {
          ep = std::current_exception();
        }
        {
          std::lock_guard<std::mutex> lk(mu);
          err = ep;
          busy = false;
        }
        cv_done.notify_one();
      }
    });
  }

  ~AsyncState() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv_start.notify_one();
    if (thr.joinable()) thr.join();
  }
};

EngramStore::EngramStore() = default;
EngramStore::~EngramStore() {
  // Always join background prefault thread strictly BEFORE layers_ can munmap()!
  prefault_.reset();
  if (async_) {
    try { wait_async(); } catch (...) {}
  }
}
EngramStore::EngramStore(EngramStore &&o) noexcept {
  o.prefault_.reset();
  if (o.async_) {
    try { o.wait_async(); } catch (...) {}
  }
  dir_ = std::move(o.dir_);
  backend_ = o.backend_;
  layers_ = std::move(o.layers_);
  async_ = std::move(o.async_);
  if (async_) {
    std::lock_guard<std::mutex> lk(async_->mu);
    async_->owner = this;
  }
}
EngramStore &EngramStore::operator=(EngramStore &&o) noexcept {
  if (this != &o) {
    prefault_.reset();
    o.prefault_.reset();
    if (async_) {
      try { wait_async(); } catch (...) {}
    }
    if (o.async_) {
      try { o.wait_async(); } catch (...) {}
    }
    dir_ = std::move(o.dir_);
    backend_ = o.backend_;
    layers_ = std::move(o.layers_);
    async_ = std::move(o.async_);
    if (async_) {
      std::lock_guard<std::mutex> lk(async_->mu);
      async_->owner = this;
    }
  }
  return *this;
}

void EngramStore::lookup_batch_bf16(int slot, int rows, const int32_t *tok_t, const int32_t *tok_tm1,
                                    const int32_t *tok_tm2, uint16_t *out_bf16) const {
  if (rows <= 0) return;
  const auto &lr = layers_.at(static_cast<size_t>(slot));
  std::vector<int64_t> flat(static_cast<size_t>(rows) * 16u);
  for (int r = 0; r < rows; ++r) {
    lr.hash_token(tok_t[r], tok_tm1[r], tok_tm2[r], flat.data() + static_cast<size_t>(r) * 16u);
  }
  lr.lookup_rows_bf16(flat.data(), rows * 16, out_bf16);
}

void EngramStore::lookup_slots_bf16(int slot_begin, int slot_end, int rows, const int32_t *tok_t,
                                    const int32_t *tok_tm1, const int32_t *tok_tm2,
                                    uint16_t *const out_ptrs[4]) const {
  if (rows <= 0 || slot_begin >= slot_end) return;
  if (slot_begin < 0 || slot_end > static_cast<int>(layers_.size()) || slot_end > 4) {
    throw std::out_of_range("hy41::EngramStore::lookup_slots_bf16: invalid slot range");
  }
  const int n_slots = slot_end - slot_begin;
  const int per_slot = rows * 16;
  std::vector<int64_t> all_flat(static_cast<size_t>(n_slots) * static_cast<size_t>(per_slot));
  for (int s = 0; s < n_slots; ++s) {
    const auto &lr = layers_[static_cast<size_t>(slot_begin + s)];
    int64_t *dst = all_flat.data() + static_cast<size_t>(s) * static_cast<size_t>(per_slot);
    for (int r = 0; r < rows; ++r) {
      lr.hash_token(tok_t[r], tok_tm1[r], tok_tm2[r], dst + static_cast<size_t>(r) * 16u);
    }
  }
  const int total = n_slots * per_slot;
  const bool is_mmap = (backend_ == EngramBackend::mmap);
  if (!is_mmap) {
    bool any_cache = false;
    for (int s = 0; s < n_slots; ++s) {
      if (layers_[static_cast<size_t>(slot_begin + s)].has_pread_cache()) {
        any_cache = true;
        break;
      }
    }
    if (any_cache) {
      struct UniqWork {
        int s = 0;
        int local_pos = 0;
        int64_t flat_idx = 0;
      };
      std::vector<UniqWork> uniq_work;
      uniq_work.reserve(static_cast<size_t>(total));
      std::array<std::vector<DupPair>, 4> slot_dups;
      std::vector<int> uniq_pos;
      for (int s = 0; s < n_slots; ++s) {
        const auto &lr = layers_[static_cast<size_t>(slot_begin + s)];
        const int64_t *s_flat = all_flat.data() + static_cast<size_t>(s) * static_cast<size_t>(per_slot);
        dedup_batch_indices(s_flat, per_slot, lr.n_rows(), uniq_pos, slot_dups[static_cast<size_t>(s)]);
        if (!slot_dups[static_cast<size_t>(s)].empty() && lr.cache_ != nullptr) {
          lr.cache_->add_dedup_hits(static_cast<uint64_t>(slot_dups[static_cast<size_t>(s)].size()));
        }
        for (int pos : uniq_pos) {
          uniq_work.push_back(UniqWork{s, pos, s_flat[pos]});
        }
      }
      const int n_uniq = static_cast<int>(uniq_work.size());
      if (n_uniq < 4) {
        for (int u = 0; u < n_uniq; ++u) {
          const UniqWork &w = uniq_work[static_cast<size_t>(u)];
          layers_[static_cast<size_t>(slot_begin + w.s)].fetch_one_pread_bf16(
              w.flat_idx, out_ptrs[slot_begin + w.s] + static_cast<size_t>(w.local_pos) * 96u);
        }
      } else {
        auto &pool = shared_engram_pool();
        const int n_chunks = std::max(1, std::min(pool.size() + 1, n_uniq));
        pool.run_parallel(n_chunks, [&](int t) {
          const int u0 = (n_uniq * t) / n_chunks;
          const int u1 = (n_uniq * (t + 1)) / n_chunks;
          for (int u = u0; u < u1; ++u) {
            const UniqWork &w = uniq_work[static_cast<size_t>(u)];
            layers_[static_cast<size_t>(slot_begin + w.s)].fetch_one_pread_bf16(
                w.flat_idx, out_ptrs[slot_begin + w.s] + static_cast<size_t>(w.local_pos) * 96u);
          }
        });
      }
      for (int s = 0; s < n_slots; ++s) {
        uint16_t *dst_base = out_ptrs[slot_begin + s];
        for (const DupPair &dp : slot_dups[static_cast<size_t>(s)]) {
          std::memcpy(dst_base + static_cast<size_t>(dp.dst) * 96u,
                      dst_base + static_cast<size_t>(dp.src) * 96u, 96u * sizeof(uint16_t));
        }
      }
      return;
    }
  }
  bool slots_mlocked = is_mmap;
  for (int s = 0; s < n_slots && slots_mlocked; ++s) {
    if (!layers_[static_cast<size_t>(slot_begin + s)].is_mlocked()) slots_mlocked = false;
  }
  // When RAM-mlocked (0 NVMe page faults), single-thread prefetched lookup for <=64 rows (rows==1 across 4 slots)
  // avoids 16-thread pool futex wakeup latency (~200-350 us), while rows>=2 (total>=128) keeps parallel decode!
  if (is_mmap && (total < 4 || (slots_mlocked && total <= 64))) {
    for (int s = 0; s < n_slots; ++s) {
      layers_[static_cast<size_t>(slot_begin + s)].lookup_row_range_bf16(
          all_flat.data() + static_cast<size_t>(s) * static_cast<size_t>(per_slot),
          0, per_slot, out_ptrs[slot_begin + s]);
    }
    return;
  }
  auto &pool = shared_engram_pool();
  // Keep high NVMe queue depth on cold 4KB page faults (M=1 L1 total=16 -> 16-way parallel; M=8 L1 total=128 -> 32-way!)
  const int mmap_chunks = (total <= 32) ? total : ((total + 3) / 4);
  const int n_chunks = std::max(1, std::min(pool.size() + 1, is_mmap ? mmap_chunks : total));
  pool.run_parallel(n_chunks, [&](int t) {
    const int g0 = (total * t) / n_chunks;
    const int g1 = (total * (t + 1)) / n_chunks;
    int pos = g0;
    while (pos < g1) {
      const int s = pos / per_slot;
      const int local0 = pos - s * per_slot;
      const int local1 = std::min(per_slot, local0 + (g1 - pos));
      layers_[static_cast<size_t>(slot_begin + s)].lookup_row_range_bf16(
          all_flat.data() + static_cast<size_t>(s) * static_cast<size_t>(per_slot),
          local0, local1, out_ptrs[slot_begin + s]);
      pos += (local1 - local0);
    }
  });
}

void EngramStore::start_async_slots(int slot_begin, int slot_end, int rows, const int32_t *tok_t,
                                    const int32_t *tok_tm1, const int32_t *tok_tm2,
                                    uint16_t *const out_ptrs[4]) {
  if (rows <= 0 || slot_begin >= slot_end) return;
  if (!async_) async_ = std::make_unique<AsyncState>();
  wait_async();
  std::lock_guard<std::mutex> lk(async_->mu);
  async_->owner = this;
  async_->slot_begin = slot_begin;
  async_->slot_end = slot_end;
  async_->rows = rows;
  async_->tok_t.assign(tok_t, tok_t + rows);
  async_->tok_tm1.assign(tok_tm1, tok_tm1 + rows);
  async_->tok_tm2.assign(tok_tm2, tok_tm2 + rows);
  for (int i = 0; i < 4; ++i) async_->out_ptrs[i] = out_ptrs[i];
  async_->err = nullptr;
  async_->busy = true;
  async_->cv_start.notify_one();
}

void EngramStore::wait_async() {
  if (!async_) return;
  std::exception_ptr ep;
  {
    std::unique_lock<std::mutex> lk(async_->mu);
    async_->cv_done.wait(lk, [&]() { return !async_->busy; });
    ep = async_->err;
    async_->err = nullptr;
  }
  if (ep) std::rethrow_exception(ep);
}

uint64_t EngramStore::probe_total_bytes(const std::string &engram_dir) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path meta_p = fs::path(engram_dir) / "engram_meta.json";
  std::ifstream mf(meta_p, std::ios::binary);
  if (!mf) return 0u;
  std::ostringstream ss;
  ss << mf.rdbuf();
  json::Value root;
  if (!json::parse(ss.str(), root) || !root.is_object()) return 0u;
  const json::Value *layers_obj = root.get_object("layers");
  if (!layers_obj) return 0u;
  static constexpr int kLayerIds[4] = {1, 11, 21, 31};
  uint64_t total = 0u;
  for (int slot = 0; slot < 4; ++slot) {
    const std::string key = std::to_string(kLayerIds[slot]);
    const json::Value *lo = layers_obj->get_object(key.c_str());
    if (!lo) return 0u;
    const std::string *fn = lo->get_string("file");
    if (!fn) return 0u;
    const auto sz = fs::file_size(fs::path(engram_dir) / *fn, ec);
    if (ec) return 0u;
    total += static_cast<uint64_t>(sz);
  }
  return total;
}

std::string EngramStore::resolve_dir(const std::string &model_dir, const std::string &explicit_dir) {
  namespace fs = std::filesystem;
  auto valid = [](const fs::path &p) -> bool {
    return fs::exists(p / "engram_meta.json") && fs::exists(p / "engram_L1.bin");
  };
  if (!explicit_dir.empty()) {
    if (valid(explicit_dir)) return explicit_dir;
    throw std::runtime_error("hy41: --engram-tables does not contain engram_meta.json + engram_L1.bin: " + explicit_dir);
  }
  if (const char *env = std::getenv("XEN_HY41_ENGRAM_DIR"); env && *env) {
    if (valid(env)) return std::string(env);
  }
  const fs::path md(model_dir);
  const std::vector<fs::path> candidates = {
      md / "Engram-FP8",
      md / "engram-fp8",
      md.parent_path() / "Engram-FP8",
      md.parent_path() / "engram-fp8",
      md.parent_path().parent_path() / "engram-fp8",
  };
  for (const auto &c : candidates) {
    if (valid(c)) return fs::canonical(c).string();
  }
  return {};
}

}  // namespace xenithium::arch::hy41
