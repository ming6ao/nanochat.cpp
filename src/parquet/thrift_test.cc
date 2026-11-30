// src/parquet/thrift_test.cc -- the Thrift compact decoder.
//
// The cases are hand-encoded structs: scalar fields, the field-id delta, an
// explicit field id, a list, a map, a nested struct, and a truncated buffer.

#include <cstdint>
#include <cstdio>
#include <string>

#include "gtest/gtest.h"
#include "src/parquet/thrift.h"
#include "tests/test_main.h"

namespace {

using nanochat::parquet::CompactReader;
using nanochat::parquet::CompactType;

TEST(ThriftTest, ScalarFields) {
  // Field 1 i32 = 7, field 2 binary = "abc", STOP.
  const std::uint8_t bytes[] = {0x15, 0x0e, 0x18, 0x03, 'a', 'b', 'c', 0x00};
  CompactReader reader(bytes, sizeof(bytes));
  int id = 0;
  CompactType type = CompactType::kStop;
  if (!reader.NextField(&id, &type) || id != 1 || type != CompactType::kI32) {
    ADD_FAILURE() << "scalar: bad field 1 header";
  } else
    EXPECT_EQ(reader.ReadInt(), 7) << "scalar: field 1 value";
  if (!reader.NextField(&id, &type) || id != 2 ||
      type != CompactType::kBinary) {
    ADD_FAILURE() << "scalar: bad field 2 header";
  } else
    EXPECT_EQ(reader.ReadBinary(), "abc") << "scalar: field 2 value";
  EXPECT_FALSE(reader.NextField(&id, &type)) << "scalar: expected STOP";
  EXPECT_TRUE(reader.ok()) << "scalar: reader error: " +
                                  std::string(reader.status().message());
}

TEST(ThriftTest, ExplicitFieldId) {
  // Field id 20 with delta 0, i32 = -3, STOP.
  const std::uint8_t bytes[] = {0x05, 0x28, 0x05, 0x00};
  CompactReader reader(bytes, sizeof(bytes));
  int id = 0;
  CompactType type = CompactType::kStop;
  if (!reader.NextField(&id, &type) || id != 20 || type != CompactType::kI32) {
    ADD_FAILURE() << "explicit id: bad header";
  } else
    EXPECT_EQ(reader.ReadInt(), -3) << "explicit id: value";
  EXPECT_FALSE(reader.NextField(&id, &type)) << "explicit id: expected STOP";
  EXPECT_TRUE(reader.ok()) << "explicit id: reader error: " +
                                  std::string(reader.status().message());
}

TEST(ThriftTest, List) {
  // Field 1 list<i32> = [1, 2, 3], STOP.
  const std::uint8_t bytes[] = {0x19, 0x35, 0x02, 0x04, 0x06, 0x00};
  CompactReader reader(bytes, sizeof(bytes));
  int id = 0;
  CompactType type = CompactType::kStop;
  EXPECT_FALSE(!reader.NextField(&id, &type) || id != 1 ||
               type != CompactType::kList)
      << "list: bad field header";
  CompactReader::ListHeader header;
  EXPECT_FALSE(!reader.ReadListHeader(&header) ||
               header.type != CompactType::kI32 || header.size != 3)
      << "list: bad list header";
  for (int i = 0; i < 3 && reader.ok(); ++i) {
    EXPECT_EQ(reader.ReadInt(), i + 1) << "list: element value";
  }
  EXPECT_FALSE(reader.NextField(&id, &type)) << "list: expected STOP";
  EXPECT_TRUE(reader.ok()) << "list: reader error: " +
                                  std::string(reader.status().message());
}

TEST(ThriftTest, SkipNestedStructAndMap) {
  // Field 1 struct { field 1 i32 = 7 }, field 2 binary = "hi", STOP.
  const std::uint8_t struct_bytes[] = {0x1c, 0x15, 0x0e, 0x00, 0x18,
                                       0x02, 'h',  'i',  0x00};
  CompactReader reader(struct_bytes, sizeof(struct_bytes));
  int id = 0;
  CompactType type = CompactType::kStop;
  EXPECT_FALSE(!reader.NextField(&id, &type) || id != 1 ||
               type != CompactType::kStruct)
      << "struct: bad field header";
  reader.Skip(type);
  if (!reader.NextField(&id, &type) || id != 2 ||
      type != CompactType::kBinary) {
    ADD_FAILURE() << "struct: skipped too far";
  } else
    EXPECT_EQ(reader.ReadBinary(), "hi") << "struct: field after skip";
  EXPECT_FALSE(reader.NextField(&id, &type)) << "struct: expected STOP";
  EXPECT_TRUE(reader.ok()) << "struct: reader error: " +
                                  std::string(reader.status().message());

  // Field 1 map<i32, i32> with two pairs, STOP.
  const std::uint8_t map_bytes[] = {0x1b, 0x02, 0x55, 0x02,
                                    0x04, 0x06, 0x08, 0x00};
  CompactReader map_reader(map_bytes, sizeof(map_bytes));
  EXPECT_FALSE(!map_reader.NextField(&id, &type) || id != 1 ||
               type != CompactType::kMap)
      << "map: bad field header";
  map_reader.Skip(type);
  EXPECT_FALSE(map_reader.NextField(&id, &type)) << "map: expected STOP";
  EXPECT_TRUE(map_reader.ok())
      << "map: reader error: " + std::string(map_reader.status().message());
}

TEST(ThriftTest, Truncation) {
  const std::uint8_t bytes[] = {0x15};
  CompactReader reader(bytes, sizeof(bytes));
  int id = 0;
  CompactType type = CompactType::kStop;
  EXPECT_TRUE(reader.NextField(&id, &type)) << "truncation: bad field header";
  reader.ReadInt();
  EXPECT_FALSE(reader.ok()) << "truncation: reader accepted a missing value";
  EXPECT_FALSE(reader.status().message().empty())
      << "truncation: no error message";
}

}  // namespace

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
