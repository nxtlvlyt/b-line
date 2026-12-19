#include "tekken_v15.hpp"

#include <string_view>
#include "xenithium/util/image.hpp"

namespace xenithium::text {
namespace {
constexpr std::string_view kTekkenPattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
}  // namespace

// The pinned v15 tokenizer reserves ids 0..999. The rest are the rank
// of the token's raw bytes plus 1000. token_str can be null for UTF-8
// fragments, so only the base64 payload is authoritative for BPE.
bool TekkenV15::read(const std::string &text, const std::string &path, std::string &err) {
  auto fail = [&](const std::string &why) { err = path + ": " + why; return false; };
  auto integer = [](const json::Value &obj, const char *key, int value) {
    const auto *v = obj.get(key);
    return v && v->is_int() && v->str == std::to_string(value);
  };
  json::Value root;
  std::string parse_error;
  if (!json::parse(text, root, &parse_error)) return fail(parse_error);
  constexpr int count = size, offset = arch::nemo::Tekken::kSpecialCount;
  const auto *cfg = root.get_object("config");
  const auto *vocab = root.get_array("vocab");
  const auto *controls = root.get_array("special_tokens");
  if (!cfg || !cfg->get_string("version") || *cfg->get_string("version") != "v15" ||
      !cfg->get_string("pattern") || *cfg->get_string("pattern") != kTekkenPattern ||
      !integer(*cfg, "num_vocab_tokens", count) || !integer(*cfg, "default_vocab_size", count) ||
      !integer(*cfg, "default_num_special_tokens", offset))
    return fail("unsupported Tekken configuration or split pattern");
  if (!vocab || vocab->arr.size() != count - offset || !controls || controls->arr.size() != offset)
    return fail("Tekken vocabulary or special token count mismatch");

  by_bytes.reserve(count - offset);
  entries.reserve(count - offset);
  for (int r = 0; r < count - offset; ++r) {
    const auto &v = vocab->arr[r];
    const auto *b64 = v.get_string("token_bytes");
    std::string bytes;
    if (!integer(v, "rank", r) || !b64 || !util::base64_decode(*b64, bytes) || bytes.empty() || bytes.size() > 1024 ||
        !by_bytes.emplace(bytes, offset + r).second)
      return fail("invalid or duplicate byte token at rank " + std::to_string(r));
    if (r < 256) {
      if (bytes.size() != 1 || static_cast<uint8_t>(bytes[0]) != r) return fail("unexpected byte alphabet");
      byte_id[r] = offset + r;
    }
    entries.emplace_back(offset + r, std::move(bytes));
  }
  // Reuse the normal added-token matching, streaming and span guards.
  json::Value list = json::Value::array();
  std::unordered_map<std::string, int> unique;
  for (int i = 0; i < offset; ++i) {
    const auto &v = controls->arr[i];
    const auto *label = v.get_string("token_str");
    const auto *control = v.get("is_control");
    if (!integer(v, "rank", i) || !label || label->empty() || !control || !control->is_bool() ||
        !unique.emplace(*label, i).second || by_bytes.count(*label))
      return fail("invalid or duplicate special token at id " + std::to_string(i));
    json::Value t = json::Value::object();
    t.set("id", json::Value::integer(i));
    t.set("content", json::Value::string(*label));
    t.set("special", json::Value::boolean(true));
    list.push(std::move(t));
  }
  header.set("added_tokens", std::move(list));
  return true;
}

}  // namespace xenithium::text
