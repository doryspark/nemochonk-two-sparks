#include "../engine_v4/codec.hpp"
#include <cassert>
#include <vector>
#include <iostream>

int main() {
    using namespace nc422;
    // Every BF16 bit pattern, including signed zeros, encoded as 128-value groups.
    const unsigned count = 65536, groups = count / 128;
    std::vector<uint8_t> packet(4 * groups + 128 * groups);
    std::vector<uint16_t> out(count);
    for (unsigned g=0; g<groups; ++g) {
        unsigned offset = 4 * groups + 128*g;
        uint32_t word = ((offset/16)<<12) | (g & 255u);
        std::memcpy(packet.data()+g*4, &word, 4);
        for (unsigned j=0; j<128; ++j)
            packet[offset + 4*(j%32) + j/32] = (g>=256 ? 128 : 0) | j;
    }
    assert(!decode_planes(packet.data(), packet.size(), (uint8_t*)out.data(), count, 1));
    for (unsigned i=0; i<count; ++i) assert(out[i]==i);
    assert(decode_planes(packet.data(), packet.size()-1, (uint8_t*)out.data(), count, 1));
    // Test all MXFP4 codes via the four-segment raw fallback.
    std::vector<uint8_t> raw(ITEM_BYTES+128), result(ITEM_BYTES);
    int32_t lengths[] = {-int(W_BYTES), -int(S_BYTES), -int(W_BYTES), -int(S_BYTES)};
    std::memcpy(raw.data(), lengths, 16);
    for (unsigned i=0; i<ITEM_BYTES; ++i) raw[i+128] = i & 255;
    assert(!decode_text4(raw.data(),raw.size(),result.data(),false));
    assert(!std::memcmp(raw.data()+128,result.data(),ITEM_BYTES));
    raw[16] = 1;
    assert(decode_text4(raw.data(),raw.size(),result.data(),false));
    std::cout << "CPU codec fixtures passed\n";
}
