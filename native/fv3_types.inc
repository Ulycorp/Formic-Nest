// fv3_types.inc -- FV3 view data structures (included before Model; functions in fv3.inc)
static const char FV3_MAGIC[8] = { 'F', 'M', 'F', 'V', '0', '0', '0', '3' };
static const uint32_t T3_L = 4096, T3_R = 12;
struct FV3Hdr { char magic[8]; uint32_t version, m, n, has_esc, fv2_data_crc; uint64_t fv2_data_len, off_tabs, off_rows, off_data, data_words, total; uint32_t data_crc, pad; };
struct FV3 {
    MappedFile file; FV3Hdr h{};
    int32_t lo[8] = { 0 }; uint32_t esc[8] = { 0 }, nsym[8] = { 0 };
    std::vector<uint32_t> freq[7], cum[7];
    std::vector<uint32_t> dec[7];          // full decode tables (all 7; GPU uses 1, 2 + the compact forms)
    std::vector<uint8_t> csym[7];          // contiguous tables: state -> symbol
    const uint32_t* rowoff = nullptr;      // [m + 1] word offsets
    const uint32_t* data = nullptr;
    bool has_esc = false;
};
