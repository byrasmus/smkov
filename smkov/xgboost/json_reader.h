// The JSON token reader used by the saved XGBoost model loader.
#ifndef SMKOV_DETAIL_XGBOOST_JSON_READER_H
#define SMKOV_DETAIL_XGBOOST_JSON_READER_H

#include <charconv>
#include <cstdint>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <smkov/base/error.h>

namespace smkov::xgboost::detail {

class ModelJson {
 public:
  using Id = std::uint32_t;
  static constexpr Id kAbsent = static_cast<Id>(-1);

  ModelJson(std::string_view bytes, const char* label) : bytes_(bytes), label_(label) {
    value(0);
    whitespace();
    if (pos_ != bytes_.size())
      malformed();
  }

  Id field(Id id, std::string_view key) const {
    if (kind(id) != '{')
      invalid("expected a saved model from Booster.save_model() or xgb.save() in JSON format");
    Id found = kAbsent;
    for (Id child = id + 1; child < tokens_[id].next;) {
      const Id value = child + 1;
      if (raw(child) == key ||
          (raw(child).find('\\') != std::string_view::npos && string(child) == key)) {
        if (found != kAbsent)
          invalid("repeated JSON model field");
        found = value;
      }
      child = tokens_[value].next;
    }
    return found;
  }

  std::vector<Id> array(Id id, const char* name) const {
    if (kind(id) != '[')
      fail("%s: invalid %s array.", label_, name);
    std::vector<Id> out;
    for (Id child = id + 1; child < tokens_[id].next; child = tokens_[child].next)
      out.push_back(child);
    return out;
  }

  char kind(Id id) const {
    return id == kAbsent ? '\0' : bytes_[tokens_[id].begin];
  }

  std::string_view raw(Id id) const {
    if (id == kAbsent)
      return {};
    const Token& token = tokens_[id];
    if (kind(id) == '"')
      return bytes_.substr(token.begin + 1, token.end - token.begin - 2);
    return bytes_.substr(token.begin, token.end - token.begin);
  }

  std::string string(Id id) const {
    if (kind(id) != '"')
      invalid("expected a JSON string");
    const auto text = raw(id);
    std::string out;
    for (std::size_t i = 0; i < text.size(); ++i) {
      const char ch = text[i];
      if (ch != '\\') {
        out.push_back(ch);
        continue;
      }
      const char escape = text[++i];
      if (escape == 'u') {
        unsigned code = hex4(text.substr(i + 1, 4));
        i += 4;
        if (code >= 0xd800 && code <= 0xdbff) {
          if (text.substr(i + 1, 2) != "\\u" || i + 6 >= text.size())
            invalid("invalid unicode in model name");
          const unsigned low = hex4(text.substr(i + 3, 4));
          if (low < 0xdc00 || low > 0xdfff)
            invalid("invalid unicode in model name");
          code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
          i += 6;
        }
        if (code == 0 || (code >= 0xdc00 && code <= 0xdfff))
          invalid("invalid unicode in model name");
        utf8(out, code);
      } else {
        constexpr std::string_view escapes = "\"\\/bfnrt";
        out.push_back("\"\\/\b\f\n\r\t"[escapes.find(escape)]);
      }
    }
    return out;
  }

  [[noreturn]] void invalid(const char* reason) const {
    fail("%s: %s.", label_, reason);
  }

 private:
  struct Token {
    Id begin;
    Id end;
    Id next;
  };
  std::string_view bytes_;
  const char* label_;
  std::vector<Token> tokens_;
  std::size_t pos_ = 0;

  [[noreturn]] void malformed() const {
    fail("%s: could not read JSON at byte %llu.", label_,
         static_cast<unsigned long long>(pos_ + 1));
  }
  char peek() const {
    return pos_ < bytes_.size() ? bytes_[pos_] : '\0';
  }
  bool take(char ch) {
    if (pos_ == bytes_.size() || bytes_[pos_] != ch)
      return false;
    ++pos_;
    return true;
  }
  void whitespace() {
    while (peek() == ' ' || peek() == '\n' || peek() == '\r' || peek() == '\t')
      ++pos_;
  }
  static bool digit(char ch) {
    return ch >= '0' && ch <= '9';
  }
  void digits() {
    if (!digit(peek()))
      malformed();
    while (digit(peek()))
      ++pos_;
  }
  void number() {
    take('-');
    if (!take('0'))
      digits();
    if (take('.'))
      digits();
    if (take('e') || take('E')) {
      if (!take('+'))
        take('-');
      digits();
    }
  }
  void quoted() {
    ++pos_;
    while (pos_ < bytes_.size()) {
      if (take('"'))
        return;
      if (take('\\')) {
        if (take('u')) {
          hex4(bytes_.substr(pos_, 4));
          pos_ += 4;
        } else {
          if (std::string_view("\"\\/bfnrt").find(peek()) == std::string_view::npos)
            malformed();
          ++pos_;
        }
      } else if (static_cast<unsigned char>(bytes_[pos_++]) < 0x20) {
        malformed();
      }
    }
    malformed();
  }
  void collection(unsigned depth) {
    const bool object = take('{');
    if (!object)
      ++pos_;
    const char end = object ? '}' : ']';
    whitespace();
    if (take(end))
      return;
    do {
      whitespace();
      if (object) {
        if (peek() != '"')
          malformed();
        value(depth);
        whitespace();
        if (!take(':'))
          malformed();
      }
      value(depth);
      whitespace();
    } while (take(','));
    if (!take(end))
      malformed();
  }
  void value(unsigned depth) {
    if (depth > 64 || tokens_.size() >= 8u * 1024u * 1024u)
      invalid("the JSON model is too complex");
    whitespace();
    const auto id = tokens_.size();
    tokens_.push_back({static_cast<Id>(pos_), 0, 0});
    const char lead = peek();
    if (lead == '{' || lead == '[') {
      collection(depth + 1);
    } else if (lead == '"') {
      quoted();
    } else if (lead == '-' || digit(lead)) {
      number();
    } else {
      const std::string_view literal = lead == 't' ? "true" : lead == 'f' ? "false" : "null";
      if (bytes_.substr(pos_, literal.size()) != literal)
        malformed();
      pos_ += literal.size();
    }
    tokens_[id].end = static_cast<Id>(pos_);
    tokens_[id].next = static_cast<Id>(tokens_.size());
  }
  unsigned hex4(std::string_view text) const {
    unsigned value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value, 16);
    if (text.size() != 4 || parsed.ec != std::errc{} || parsed.ptr != text.data() + 4)
      malformed();
    return value;
  }
  static void utf8(std::string& out, unsigned code) {
    if (code < 0x80) {
      out.push_back(static_cast<char>(code));
      return;
    }
    const unsigned count = code < 0x800 ? 1 : code < 0x10000 ? 2 : 3;
    const unsigned prefix = count == 1 ? 0xc0 : count == 2 ? 0xe0 : 0xf0;
    out.push_back(static_cast<char>(prefix | (code >> (6 * count))));
    for (unsigned i = count; i > 0; --i)
      out.push_back(static_cast<char>(0x80 | ((code >> (6 * (i - 1))) & 0x3f)));
  }
};

inline double json_double(std::string_view text) {
  if (text.empty())
    return std::numeric_limits<double>::quiet_NaN();
  double number = 0;
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11) || defined(_MSC_VER)
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), number);
  if (parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size())
    return number;
#else
  std::istringstream input{std::string(text)};
  input.imbue(std::locale::classic());
  if (input >> number && input.eof())
    return number;
#endif
  return std::numeric_limits<double>::quiet_NaN();
}

}  // namespace smkov::xgboost::detail

#endif  // SMKOV_DETAIL_XGBOOST_JSON_READER_H
