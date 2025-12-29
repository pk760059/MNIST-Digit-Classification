#include "mnist_reader.h"
#include <fstream>
#include <iostream>
#include <algorithm>

uint32_t MNISTReader::swapEndian(uint32_t val) {
    return ((val & 0xFF000000) >> 24) |
           ((val & 0x00FF0000) >> 8)  |
           ((val & 0x0000FF00) << 8)  |
           ((val & 0x000000FF) << 24);
}

std::vector<std::vector<double>> MNISTReader::readImages(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        std::cerr << "Cannot open file: " << filename << std::endl;
        return {};
    }

    uint32_t magic, numImages, rows, cols;
    file.read(reinterpret_cast<char*>(&magic), 4);
    file.read(reinterpret_cast<char*>(&numImages), 4);
    file.read(reinterpret_cast<char*>(&rows), 4);
    file.read(reinterpret_cast<char*>(&cols), 4);

    magic = swapEndian(magic);
    numImages = swapEndian(numImages);
    rows = swapEndian(rows);
    cols = swapEndian(cols);

    std::vector<std::vector<double>> images(numImages, std::vector<double>(rows * cols));
    for (auto& img : images) {
        std::vector<uint8_t> buffer(rows * cols);
        file.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
        std::transform(buffer.begin(), buffer.end(), img.begin(), 
                      [](uint8_t v) { return static_cast<double>(v); });
    }
    return images;
}

std::vector<uint8_t> MNISTReader::readLabels(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        std::cerr << "Cannot open my file: " << filename << std::endl;
        return {};
    }

    uint32_t magic, numLabels;
    file.read(reinterpret_cast<char*>(&magic), 4);
    file.read(reinterpret_cast<char*>(&numLabels), 4);

    magic = swapEndian(magic);
    numLabels = swapEndian(numLabels);

    std::vector<uint8_t> labels(numLabels);
    file.read(reinterpret_cast<char*>(labels.data()), numLabels);
    return labels;
}

void MNISTReader::normalizeImages(std::vector<std::vector<double>>& images) {
    for (auto& img : images) {
        for (auto& pixel : img) {
            pixel /= 255.0;  // Normalize to [0,1]
        }
    }
}

void MNISTReader::normalizeImages(std::vector<std::vector<double>>& images) {
    std::ifstream
}