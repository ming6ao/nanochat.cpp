// src/tokenizer/split_pattern_test.cc -- the fixed nanochat splitter.
//
// Checks the curated split cases fromthe possessive and lookahead edge cases,
// the Unicode table boundaries, and a deterministic random corpus.

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"
#include "src/tokenizer/split_pattern.h"
#include "src/tokenizer/unicode_tables.inc"
#include "tests/test_main.h"

namespace {

std::string Join(const std::vector<std::string_view>& pieces) {
  std::string joined;
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    if (i != 0) joined += ", ";
    joined += std::string(pieces[i]);
  }
  return joined;
}

void ExpectPieces(const std::string& input,
                  const std::vector<std::string>& expected) {
  const std::vector<std::string_view> pieces = nanochat::SplitPattern(input);
  ASSERT_EQ(pieces.size(), expected.size())
      << "split of '" + input + "' gave [" + Join(pieces) + "], expected " +
             std::to_string(expected.size()) + " pieces";
  for (std::size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(pieces[i], expected[i])
        << "split of '" + input + "' piece " + std::to_string(i) + " is '" +
               std::string(pieces[i]) + "', expected '" + expected[i] + "'";
  }
}

TEST(SplitPatternTest, PatternText) {
  const std::string expected =
      "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|"
      "\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|"
      "\\s*[\\r\\n]|\\s+(?!\\S)|\\s+";
  EXPECT_EQ(nanochat::NanochatSplitPattern(), expected)
      << "NanochatSplitPattern does not match the frozen pattern";
}

TEST(SplitPatternTest, CuratedSplits) {
  // The possessive edge case from
  ExpectPieces(" !abc", {" !", "abc"});
  ExpectPieces("", {});
  // Alternative 1: apostrophe plus contraction.
  ExpectPieces("don't", {"don", "'t"});
  ExpectPieces("I'll", {"I", "'ll"});
  ExpectPieces("we've", {"we", "'ve"});
  ExpectPieces("they're", {"they", "'re"});
  ExpectPieces("he's", {"he", "'s"});
  ExpectPieces("'l", {"'l"});
  // Alternative 2: optional symbol, then letters.
  ExpectPieces("@user", {"@user"});
  ExpectPieces("cafe\xCC\x81", {"cafe", "\xCC\x81"});
  ExpectPieces(
      "\xE2\x80\x83"
      "a",
      {"\xE2\x80\x83"
       "a"});
  ExpectPieces(
      "a\xE2\x80\x83"
      "b",
      {"a",
       "\xE2\x80\x83"
       "b"});
  // Alternative 3: one or two numbers.
  ExpectPieces("1234", {"12", "34"});
  ExpectPieces("3.14", {"3", ".", "14"});
  ExpectPieces("123 456", {"12", "3", " ", "45", "6"});
  // Alternative 4: optional space, symbols, and line ends.
  ExpectPieces("Hello, World!", {"Hello", ",", " World", "!"});
  ExpectPieces("!!!\n", {"!!!\n"});
  // Alternative 5: whitespace, then a line end.
  ExpectPieces("\n", {"\n"});
  ExpectPieces("\r\n", {"\r\n"});
  ExpectPieces("  \n", {"  \n"});
  ExpectPieces("a\nb", {"a", "\n", "b"});
  ExpectPieces("one\r\ntwo", {"one", "\r\n", "two"});
  // Alternative 6: trailing whitespace, with the negative lookahead.
  ExpectPieces("word ", {"word", " "});
  ExpectPieces("a  ", {"a", "  "});
  ExpectPieces("a   b", {"a", "  ", " b"});
  // Alternative 7: a whitespace run.
  ExpectPieces("   ", {"   "});
  ExpectPieces("  \t  ", {"  \t  "});
  // Multi-byte letters and whitespace.
  ExpectPieces("\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E",
               {"\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E"});
  ExpectPieces("\xC2\xA0", {"\xC2\xA0"});
}

TEST(SplitPatternTest, UnicodeTables) {
  const auto check = [](const nanochat::unicode::Range* ranges,
                        std::size_t count, bool (*predicate)(std::uint32_t),
                        const char* name) {
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t first = ranges[i].first;
      const std::uint32_t last = ranges[i].last;
      ASSERT_LE(first, last)
          << std::string(name) + " range is empty or inverted";
      ASSERT_FALSE(!predicate(first) || !predicate(last))
          << std::string(name) + " range endpoints are not classified";
      ASSERT_FALSE(first > 0 && predicate(first - 1))
          << std::string(name) + " classifies the value below a range";
      ASSERT_FALSE(last < 0x10FFFFu && predicate(last + 1))
          << std::string(name) + " classifies the value above a range";
    }
  };
  check(nanochat::unicode::kLetterRanges, nanochat::unicode::kLetterRangeCount,
        nanochat::IsUnicodeLetter, "letter");
  check(nanochat::unicode::kNumberRanges, nanochat::unicode::kNumberRangeCount,
        nanochat::IsUnicodeNumber, "number");
  check(nanochat::unicode::kWhitespaceRanges,
        nanochat::unicode::kWhitespaceRangeCount, nanochat::IsUnicodeWhitespace,
        "whitespace");

  EXPECT_FALSE(!nanochat::IsUnicodeLetter('A') ||
               !nanochat::IsUnicodeLetter(0x65E5) ||
               nanochat::IsUnicodeLetter('1') || nanochat::IsUnicodeLetter(' '))
      << "letter predicate disagrees with known code points";
  EXPECT_FALSE(!nanochat::IsUnicodeNumber('7') ||
               !nanochat::IsUnicodeNumber(0x0660) ||
               nanochat::IsUnicodeNumber('a'))
      << "number predicate disagrees with known code points";
  EXPECT_FALSE(!nanochat::IsUnicodeWhitespace(' ') ||
               !nanochat::IsUnicodeWhitespace('\t') ||
               !nanochat::IsUnicodeWhitespace('\n') ||
               !nanochat::IsUnicodeWhitespace(0x00A0) ||
               nanochat::IsUnicodeWhitespace('a'))
      << "whitespace predicate disagrees with known code points";
}

TEST(SplitPatternTest, RandomCorpus) {
  const std::vector<std::string> atoms = {
      "a",        "Z",        "0",        "7",           "'",
      "!",        "?",        ".",        ",",           " ",
      "\t",       "\n",       "\r",       "\xC3\xA9",    "\xE6\x97\xA5",
      "\xCE\xB1", "\xD0\x96", "\xC2\xA0", "\xE2\x80\x83"};
  std::mt19937 generator(20240517u);
  std::uniform_int_distribution<int> length_distribution(0, 12);
  std::uniform_int_distribution<std::size_t> atom_distribution(
      0, atoms.size() - 1);
  for (int trial = 0; trial < 20000; ++trial) {
    const int length = length_distribution(generator);
    std::string text;
    for (int index = 0; index < length; ++index) {
      text += atoms[atom_distribution(generator)];
    }
    const std::vector<std::string_view> pieces = nanochat::SplitPattern(text);
    std::string rebuilt;
    for (std::string_view piece : pieces) {
      ASSERT_FALSE(piece.empty()) << "random split produced an empty piece";
      rebuilt += piece;
      const std::vector<std::string_view> again = nanochat::SplitPattern(piece);
      ASSERT_FALSE(again.size() != 1 || again[0] != piece)
          << "random split is not idempotent for '" + text + "'";
    }
    ASSERT_EQ(rebuilt, text) << "random split does not rebuild '" + text + "'";
  }
}

}  // namespace

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
