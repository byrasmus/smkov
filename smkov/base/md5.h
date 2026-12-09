// Self-contained RFC 1321 MD5 digest for in-memory source and header hashing.

#ifndef SMKOV_RUNTIME_DETAIL_MD5_H
#define SMKOV_RUNTIME_DETAIL_MD5_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace smkov {
namespace runtime {
namespace detail {

class Md5 {
 public:
  Md5() {
    reset();
  }

  void reset() {
    state_ = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u};
    total_bytes_ = 0;
    buf_len_ = 0;
  }

  void update(const void* data, std::size_t len) {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    total_bytes_ += len;
    if (buf_len_ > 0) {
      const std::size_t take = (len < 64u - buf_len_) ? len : (64u - buf_len_);
      std::memcpy(buf_.data() + buf_len_, bytes, take);
      buf_len_ += take;
      bytes += take;
      len -= take;
      if (buf_len_ == 64u) {
        transform(buf_.data());
        buf_len_ = 0;
      }
    }
    while (len >= 64u) {
      transform(bytes);
      bytes += 64u;
      len -= 64u;
    }
    if (len > 0) {
      std::memcpy(buf_.data(), bytes, len);
      buf_len_ = len;
    }
  }

  std::string finalize_hex() {
    const std::uint64_t bit_len = total_bytes_ * 8u;
    const std::uint8_t pad_one = 0x80u;
    update(&pad_one, 1u);
    static constexpr std::uint8_t kZeros[64] = {};
    const std::size_t pad_zeros = (buf_len_ <= 56u) ? (56u - buf_len_) : (120u - buf_len_);
    if (pad_zeros > 0) {
      update(kZeros, pad_zeros);
    }
    std::uint8_t len_bytes[8];
    for (int i = 0; i < 8; ++i) {
      len_bytes[i] = static_cast<std::uint8_t>((bit_len >> (i * 8)) & 0xffu);
    }
    update(len_bytes, 8u);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32u, '0');
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t w = state_[static_cast<std::size_t>(i)];
      for (int b = 0; b < 4; ++b) {
        const std::uint8_t v = static_cast<std::uint8_t>((w >> (b * 8)) & 0xffu);
        const std::size_t pos = static_cast<std::size_t>((i * 4 + b) * 2);
        out[pos] = kHex[v >> 4];
        out[pos + 1u] = kHex[v & 0x0fu];
      }
    }
    return out;
  }

 private:
  static std::uint32_t rotl(std::uint32_t x, unsigned n) {
    return (x << n) | (x >> (32u - n));
  }

  void transform(const std::uint8_t block[64]) {
    static constexpr std::uint32_t kSinTable[64] = {
        0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au, 0xa8304613u,
        0xfd469501u, 0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu, 0x6b901122u, 0xfd987193u,
        0xa679438eu, 0x49b40821u, 0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau, 0xd62f105du,
        0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u, 0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu,
        0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au, 0xfffa3942u, 0x8771f681u, 0x6d9d6122u,
        0xfde5380cu, 0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u, 0x289b7ec6u, 0xeaa127fau,
        0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u, 0xf4292244u,
        0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
        0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u, 0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu,
        0xeb86d391u};
    static constexpr unsigned kShifts[64] = {
        7,  12, 17, 22, 7,  12, 17, 22, 7,  12, 17, 22, 7,  12, 17, 22, 5,  9,  14, 20, 5,  9,
        14, 20, 5,  9,  14, 20, 5,  9,  14, 20, 4,  11, 16, 23, 4,  11, 16, 23, 4,  11, 16, 23,
        4,  11, 16, 23, 6,  10, 15, 21, 6,  10, 15, 21, 6,  10, 15, 21, 6,  10, 15, 21};

    std::uint32_t m[16];
    for (int i = 0; i < 16; ++i) {
      const int o = i * 4;
      m[i] = static_cast<std::uint32_t>(block[o]) |
             (static_cast<std::uint32_t>(block[o + 1]) << 8) |
             (static_cast<std::uint32_t>(block[o + 2]) << 16) |
             (static_cast<std::uint32_t>(block[o + 3]) << 24);
    }

    std::uint32_t a = state_[0];
    std::uint32_t b = state_[1];
    std::uint32_t c = state_[2];
    std::uint32_t d = state_[3];

    for (unsigned i = 0; i < 64u; ++i) {
      std::uint32_t f = 0;
      unsigned g = 0;
      if (i < 16u) {
        f = (b & c) | ((~b) & d);
        g = i;
      } else if (i < 32u) {
        f = (d & b) | ((~d) & c);
        g = (5u * i + 1u) & 15u;
      } else if (i < 48u) {
        f = b ^ c ^ d;
        g = (3u * i + 5u) & 15u;
      } else {
        f = c ^ (b | (~d));
        g = (7u * i) & 15u;
      }
      const std::uint32_t tmp = d;
      d = c;
      c = b;
      b = b + rotl(a + f + kSinTable[i] + m[g], kShifts[i]);
      a = tmp;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
  }

  std::array<std::uint32_t, 4> state_{};
  std::array<std::uint8_t, 64> buf_{};
  std::uint64_t total_bytes_ = 0;
  std::size_t buf_len_ = 0;
};

}  // namespace detail
}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_RUNTIME_DETAIL_MD5_H
