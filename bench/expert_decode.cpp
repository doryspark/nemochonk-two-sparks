#include "../engine_v4/codec.hpp"

extern "C" int unpack(const uint8_t *packet, uint32_t length, uint8_t *output) {
    return nc422::decode_text4(packet, length, output, true);
}
