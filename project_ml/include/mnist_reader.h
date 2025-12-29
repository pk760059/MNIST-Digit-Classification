#ifndef MNIST_READER_H
#define MNIST_READER_H

#include <vector>
#include <string>
#include <cstdint>

class MNISTReader {
public:
    static std::vector<std::vector<double>> readImages(const std::string& filename);
    static std::vector<uint8_t> readLabels(const std::string& filename);
    static void normalizeImages(std::vector<std::vector<double>>& images);
    static uint32_t swapEndian(uint32_t val);
};

#endif