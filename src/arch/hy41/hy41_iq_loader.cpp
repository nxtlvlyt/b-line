// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/arch/hy41/hy41_iq_loader.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace xenithium::arch::hy41 {

int hy41_open_readonly_isolated_fd(const std::string &path, int min_fd) {
  for (int attempt = 0; attempt < 2; ++attempt) {
    const int raw_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (raw_fd < 0) {
      throw std::runtime_error("hy41_iq_loader: open failed: " + path + ": " + std::strerror(errno));
    }
    if (min_fd > 0 && raw_fd < min_fd) {
      const int hi_fd = ::fcntl(raw_fd, F_DUPFD_CLOEXEC, min_fd);
      if (hi_fd >= 0) {
        ::close(raw_fd);
        return hi_fd;
      }
      if (errno == EBADF) {
        // raw_fd was invalidated externally before F_DUPFD_CLOEXEC; never double-close it.
        if (attempt == 0) continue;
        throw std::runtime_error("hy41_iq_loader: fcntl(F_DUPFD_CLOEXEC) failed with EBADF after retry: " + path);
      }
    }
    return raw_fd;
  }
  throw std::runtime_error("hy41_iq_loader: open failed after EBADF retry: " + path);
}

Hy41ShardFdCache::~Hy41ShardFdCache() { close_all(); }

int Hy41ShardFdCache::get_fd(const std::string &path) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = fds_.find(path);
  if (it != fds_.end() && it->second >= 0) return it->second;
  const int fd = hy41_open_readonly_isolated_fd(path, min_fd_);
  fds_[path] = fd;
  return fd;
}

int Hy41ShardFdCache::reopen_on_ebadf(const std::string &path, int bad_fd) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = fds_.find(path);
  if (it != fds_.end() && it->second >= 0 && it->second != bad_fd) {
    return it->second;  // Already refreshed by another thread.
  }
  const int fresh_fd = hy41_open_readonly_isolated_fd(path, min_fd_);
  // Intentionally do NOT ::close(bad_fd): EBADF confirms it was already closed externally and the slot may
  // already have been reassigned to another thread.
  fds_[path] = fresh_fd;
  return fresh_fd;
}

size_t Hy41ShardFdCache::size() const {
  std::lock_guard<std::mutex> lk(mu_);
  return fds_.size();
}

void Hy41ShardFdCache::close_all() {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto &kv : fds_) {
    if (kv.second >= 0) {
      ::close(kv.second);
      kv.second = -1;
    }
  }
  fds_.clear();
}

void hy41_pread_exact_with_retry(const std::string &shard_path, void *dst, size_t nbytes,
                                 uint64_t offset, const std::string &ctx,
                                 Hy41ShardFdCache *fd_cache) {
  if (nbytes == 0) return;
  struct ScopedIsolatedFd {
    int fd = -1;
    explicit ScopedIsolatedFd(int f) : fd(f) {}
    ~ScopedIsolatedFd() {
      if (fd >= 0) ::close(fd);
    }
    ScopedIsolatedFd(const ScopedIsolatedFd &) = delete;
    ScopedIsolatedFd &operator=(const ScopedIsolatedFd &) = delete;
  };

  ScopedIsolatedFd local_fd(fd_cache ? -1 : hy41_open_readonly_isolated_fd(shard_path));
  int fd = fd_cache ? fd_cache->get_fd(shard_path) : local_fd.fd;
  uint8_t *p = reinterpret_cast<uint8_t *>(dst);
  size_t done = 0;
  bool retried_ebadf = false;
  while (done < nbytes) {
    const ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
    if (r > 0) {
      done += static_cast<size_t>(r);
      continue;
    }
    if (r < 0) {
      if (errno == EINTR) continue;
      if (errno == EBADF && !retried_ebadf) {
        retried_ebadf = true;
        std::fprintf(stderr,
                     "hy41_iq_loader: warn: EBADF on fd=%d (%s, ctx=%s); reopening isolated fd and retrying\n",
                     fd, shard_path.c_str(), ctx.c_str());
        if (fd_cache) {
          fd = fd_cache->reopen_on_ebadf(shard_path, fd);
        } else {
          // Do not ::close(local_fd.fd) after EBADF; detach and open a fresh isolated descriptor.
          local_fd.fd = -1;
          local_fd.fd = hy41_open_readonly_isolated_fd(shard_path);
          fd = local_fd.fd;
        }
        continue;
      }
      throw std::runtime_error("hy41_iq_loader: pread failed on " + ctx + ": " + std::strerror(errno));
    }
    throw std::runtime_error("hy41_iq_loader: unexpected EOF on " + ctx);
  }
}

namespace {

std::string iq_tensor_name(const std::string &base_name, Hy41MatrixFmt fmt) {
  return base_name + "_" + hy41_matrix_fmt_name(fmt);
}

void read_expert_slices(const model::Checkpoint &ck, const std::string &tensor_name,
                        const std::vector<int32_t> &slot_to_global, size_t bytes_per_expert,
                        uint8_t *dst_buf, Hy41ShardFdCache *fd_cache) {
  const model::TensorInfo &ti = ck.at(tensor_name);
  if (ti.shape.empty()) {
    throw std::runtime_error("hy41_iq_loader: scalar tensor unexpected for " + tensor_name);
  }
  const int64_t n_exp_total = ti.shape[0];
  if (static_cast<uint64_t>(n_exp_total) * bytes_per_expert != ti.bytes) {
    throw std::runtime_error("hy41_iq_loader: byte size mismatch for " + tensor_name);
  }
  const std::string &shard_path = ck.shards().at(ti.shard).path;
  for (size_t slot = 0; slot < slot_to_global.size(); ++slot) {
    const int32_t ge = slot_to_global[slot];
    if (ge < 0 || ge >= n_exp_total) {
      throw std::out_of_range("hy41_iq_loader: expert index out of range for " + tensor_name);
    }
    const uint64_t off = ti.offset + static_cast<uint64_t>(ge) * bytes_per_expert;
    hy41_pread_exact_with_retry(shard_path, dst_buf + slot * bytes_per_expert, bytes_per_expert, off,
                                tensor_name, fd_cache);
  }
}

}  // namespace

// hy41_matrix_expert_bytes, detect_hy41_layer_formats, detect_hy41_pack_summary live inline in pack_format.hpp.

Hy41LayerExpertsHost load_hy41_layer_experts_host(const model::Checkpoint &ck, int lid,
                                                  const std::vector<int32_t> &slot_to_global,
                                                  int moe_hidden, int moe_inter, bool keep_raw_iq,
                                                  Hy41ShardFdCache *fd_cache) {
  if (slot_to_global.empty()) throw std::invalid_argument("load_hy41_layer_experts_host: empty slot_to_global");
  if ((moe_hidden % 256) != 0 || (moe_inter % 256) != 0) {
    throw std::invalid_argument("load_hy41_layer_experts_host: dims must be multiples of 256");
  }
  Hy41LayerExpertsHost out;
  out.fmt = detect_hy41_layer_formats(ck, lid);
  out.moe_hidden = moe_hidden;
  out.moe_inter = moe_inter;
  out.e_local = static_cast<int>(slot_to_global.size());
  out.slot_to_global = slot_to_global;

  Hy41ShardFdCache local_fd_cache;
  Hy41ShardFdCache *active_fds = fd_cache ? fd_cache : &local_fd_cache;
  const std::string pfx = "model.layers." + std::to_string(lid) + ".mlp.experts.";

  // 1. gate_up_proj [2 * moe_inter, moe_hidden]
  if (out.fmt.gu_fmt == Hy41MatrixFmt::int4) {
    const size_t pk_e = static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden / 8);
    const size_t sc_e = static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden / 128);
    out.gu_int4_packed.resize(static_cast<size_t>(out.e_local) * pk_e);
    out.gu_int4_scale.resize(static_cast<size_t>(out.e_local) * sc_e);
    read_expert_slices(ck, pfx + "gate_up_proj_packed", slot_to_global, pk_e * 4u,
                       reinterpret_cast<uint8_t *>(out.gu_int4_packed.data()), active_fds);
    read_expert_slices(ck, pfx + "gate_up_proj_scale", slot_to_global, sc_e * 2u,
                       reinterpret_cast<uint8_t *>(out.gu_int4_scale.data()), active_fds);
  } else {
    const Hy41IqFmt iq = hy41_to_iq_fmt(out.fmt.gu_fmt);
    const size_t exp_b = hy41_matrix_expert_bytes(2 * moe_inter, moe_hidden, out.fmt.gu_fmt);
    std::vector<uint8_t> raw(static_cast<size_t>(out.e_local) * exp_b);
    read_expert_slices(ck, iq_tensor_name(pfx + "gate_up_proj", out.fmt.gu_fmt), slot_to_global, exp_b, raw.data(), active_fds);
    if (keep_raw_iq) {
      out.gu_iq_raw = std::move(raw);
    } else {
      out.gu_iq_soa16.resize(raw.size() / 2u);
      repack_hy41_iq_soa16(raw.data(), reinterpret_cast<uint8_t *>(out.gu_iq_soa16.data()),
                           out.e_local, 2 * moe_inter, moe_hidden, iq);
    }
  }

  // 2. down_proj [moe_hidden, moe_inter]
  if (out.fmt.dn_fmt == Hy41MatrixFmt::int4) {
    const size_t pk_e = static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter / 8);
    const size_t sc_e = static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter / 128);
    out.dn_int4_packed.resize(static_cast<size_t>(out.e_local) * pk_e);
    out.dn_int4_scale.resize(static_cast<size_t>(out.e_local) * sc_e);
    read_expert_slices(ck, pfx + "down_proj_packed", slot_to_global, pk_e * 4u,
                       reinterpret_cast<uint8_t *>(out.dn_int4_packed.data()), active_fds);
    read_expert_slices(ck, pfx + "down_proj_scale", slot_to_global, sc_e * 2u,
                       reinterpret_cast<uint8_t *>(out.dn_int4_scale.data()), active_fds);
  } else {
    const Hy41IqFmt iq = hy41_to_iq_fmt(out.fmt.dn_fmt);
    const size_t exp_b = hy41_matrix_expert_bytes(moe_hidden, moe_inter, out.fmt.dn_fmt);
    std::vector<uint8_t> raw(static_cast<size_t>(out.e_local) * exp_b);
    read_expert_slices(ck, iq_tensor_name(pfx + "down_proj", out.fmt.dn_fmt), slot_to_global, exp_b, raw.data(), active_fds);
    if (keep_raw_iq) {
      out.dn_iq_raw = std::move(raw);
    } else {
      out.dn_iq_soa16.resize(raw.size() / 2u);
      repack_hy41_iq_soa16(raw.data(), reinterpret_cast<uint8_t *>(out.dn_iq_soa16.data()),
                           out.e_local, moe_hidden, moe_inter, iq);
    }
  }

  return out;
}

Hy41LayerExpertsDev upload_hy41_layer_experts(sycl::queue &q, const Hy41LayerExpertsHost &host, int hot_experts) {
  Hy41LayerExpertsDev dev;
  dev.fmt = host.fmt;
  dev.e_local = host.e_local;
  dev.hot_experts = std::clamp(hot_experts, 0, host.e_local);
  dev.moe_hidden = host.moe_hidden;
  dev.moe_inter = host.moe_inter;
  const int cold = dev.e_local - dev.hot_experts;

  auto copy_int4 = [&](const std::vector<uint32_t> &pk, const std::vector<uint16_t> &sc,
                       size_t pk_e, size_t sc_e,
                       uint32_t *&pk_d, bf16 *&sc_d, uint32_t *&pk_h, uint16_t *&sc_h) {
    if (dev.hot_experts > 0) {
      const size_t n_pk = static_cast<size_t>(dev.hot_experts) * pk_e;
      const size_t n_sc = static_cast<size_t>(dev.hot_experts) * sc_e;
      pk_d = sycl::malloc_device<uint32_t>(n_pk, q);
      sc_d = sycl::malloc_device<bf16>(n_sc, q);
      q.memcpy(pk_d, pk.data(), n_pk * sizeof(uint32_t));
      q.memcpy(sc_d, sc.data(), n_sc * sizeof(uint16_t));
    }
    if (cold > 0) {
      const size_t n_pk = static_cast<size_t>(cold) * pk_e;
      const size_t n_sc = static_cast<size_t>(cold) * sc_e;
      pk_h = sycl::malloc_host<uint32_t>(n_pk, q);
      sc_h = sycl::malloc_host<uint16_t>(n_sc, q);
      std::memcpy(pk_h, pk.data() + static_cast<size_t>(dev.hot_experts) * pk_e, n_pk * sizeof(uint32_t));
      std::memcpy(sc_h, sc.data() + static_cast<size_t>(dev.hot_experts) * sc_e, n_sc * sizeof(uint16_t));
    }
  };

  auto copy_iq = [&](const std::vector<uint16_t> &soa, size_t u16_e, uint16_t *&d_ptr, uint16_t *&h_ptr) {
    if (dev.hot_experts > 0) {
      const size_t n_u16 = static_cast<size_t>(dev.hot_experts) * u16_e;
      d_ptr = sycl::malloc_device<uint16_t>(n_u16, q);
      q.memcpy(d_ptr, soa.data(), n_u16 * sizeof(uint16_t));
    }
    if (cold > 0) {
      const size_t n_u16 = static_cast<size_t>(cold) * u16_e;
      h_ptr = sycl::malloc_host<uint16_t>(n_u16, q);
      std::memcpy(h_ptr, soa.data() + static_cast<size_t>(dev.hot_experts) * u16_e, n_u16 * sizeof(uint16_t));
    }
  };

  try {
    if (host.fmt.gu_fmt == Hy41MatrixFmt::int4) {
      copy_int4(host.gu_int4_packed, host.gu_int4_scale,
                static_cast<size_t>(2 * host.moe_inter) * static_cast<size_t>(host.moe_hidden / 8),
                static_cast<size_t>(2 * host.moe_inter) * static_cast<size_t>(host.moe_hidden / 128),
                dev.gu_int4_packed_dev, dev.gu_int4_scale_dev, dev.gu_int4_packed_host, dev.gu_int4_scale_host);
    } else {
      const size_t u16_e = hy41_matrix_expert_bytes(2 * host.moe_inter, host.moe_hidden, host.fmt.gu_fmt) / 2u;
      copy_iq(host.gu_iq_soa16, u16_e, dev.gu_iq_soa16_dev, dev.gu_iq_soa16_host);
    }
    if (host.fmt.dn_fmt == Hy41MatrixFmt::int4) {
      copy_int4(host.dn_int4_packed, host.dn_int4_scale,
                static_cast<size_t>(host.moe_hidden) * static_cast<size_t>(host.moe_inter / 8),
                static_cast<size_t>(host.moe_hidden) * static_cast<size_t>(host.moe_inter / 128),
                dev.dn_int4_packed_dev, dev.dn_int4_scale_dev, dev.dn_int4_packed_host, dev.dn_int4_scale_host);
    } else {
      const size_t u16_e = hy41_matrix_expert_bytes(host.moe_hidden, host.moe_inter, host.fmt.dn_fmt) / 2u;
      copy_iq(host.dn_iq_soa16, u16_e, dev.dn_iq_soa16_dev, dev.dn_iq_soa16_host);
    }
    q.wait();
  } catch (...) {
    free_hy41_layer_experts(q, dev);
    throw;
  }
  return dev;
}

void free_hy41_layer_experts(sycl::queue &q, Hy41LayerExpertsDev &d) {
  if (d.gu_int4_packed_dev) sycl::free(d.gu_int4_packed_dev, q);
  if (d.gu_int4_scale_dev) sycl::free(d.gu_int4_scale_dev, q);
  if (d.gu_iq_soa16_dev) sycl::free(d.gu_iq_soa16_dev, q);
  if (d.dn_int4_packed_dev) sycl::free(d.dn_int4_packed_dev, q);
  if (d.dn_int4_scale_dev) sycl::free(d.dn_int4_scale_dev, q);
  if (d.dn_iq_soa16_dev) sycl::free(d.dn_iq_soa16_dev, q);
  if (d.gu_int4_packed_host) sycl::free(d.gu_int4_packed_host, q);
  if (d.gu_int4_scale_host) sycl::free(d.gu_int4_scale_host, q);
  if (d.gu_iq_soa16_host) sycl::free(d.gu_iq_soa16_host, q);
  if (d.dn_int4_packed_host) sycl::free(d.dn_int4_packed_host, q);
  if (d.dn_int4_scale_host) sycl::free(d.dn_int4_scale_host, q);
  if (d.dn_iq_soa16_host) sycl::free(d.dn_iq_soa16_host, q);
  d = {};
}

}  // namespace xenithium::arch::hy41
